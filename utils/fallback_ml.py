import math
import re
import json

class PurePythonTFIDF:
    """
    A pure Python implementation of a TF-IDF vectorizer.
    Matches standard scikit-learn interface.
    """
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.vocabulary_ = {}
        self.feature_names_ = []
        self.idf_ = {}
        self.doc_count_ = 0

    def _tokenize(self, text):
        return re.findall(r'\b\w+\b', text.lower())

    def fit(self, raw_documents):
        """Fits vocabulary and computes IDFs."""
        doc_word_counts = []
        vocab_counts = {}
        df = {}
        
        for doc in raw_documents:
            tokens = self._tokenize(doc)
            unique_tokens = set(tokens)
            doc_word_counts.append(len(tokens))
            
            for t in tokens:
                vocab_counts[t] = vocab_counts.get(t, 0) + 1
            for t in unique_tokens:
                df[t] = df.get(t, 0) + 1
                
        # Select top max_features
        sorted_vocab = sorted(vocab_counts.items(), key=lambda x: x[1], reverse=True)
        top_vocab = sorted_vocab[:self.max_features]
        
        self.vocabulary_ = {word: i for i, (word, _) in enumerate(top_vocab)}
        self.feature_names_ = [word for word, _ in top_vocab]
        self.doc_count_ = len(raw_documents)
        
        # Calculate IDF with smoothing
        for word in self.vocabulary_:
            doc_freq = df.get(word, 0)
            # smoothed idf = ln((1 + N) / (1 + df)) + 1
            self.idf_[word] = math.log((1 + self.doc_count_) / (1 + doc_freq)) + 1.0
            
        return self

    def transform(self, raw_documents):
        """Transforms documents to sparse matrices represented as lists of dicts."""
        sparse_vectors = []
        for doc in raw_documents:
            tokens = self._tokenize(doc)
            tf = {}
            for t in tokens:
                if t in self.vocabulary_:
                    tf[t] = tf.get(t, 0) + 1
            
            # Compute TF-IDF values
            tfidf_vec = {}
            # L2 norm components
            l2_sum = 0.0
            for word, count in tf.items():
                tfidf_val = count * self.idf_[word]
                tfidf_vec[word] = tfidf_val
                l2_sum += tfidf_val ** 2
                
            # Normalize vector (L2 norm)
            if l2_sum > 0:
                norm = math.sqrt(l2_sum)
                for word in tfidf_vec:
                    tfidf_vec[word] /= norm
                    
            sparse_vectors.append(tfidf_vec)
        return sparse_vectors

    def fit_transform(self, raw_documents):
        return self.fit(raw_documents).transform(raw_documents)

    def get_feature_names_out(self):
        return self.feature_names_

    def save(self, filepath):
        """Saves vectorizer state to a JSON file."""
        state = {
            "max_features": self.max_features,
            "vocabulary": self.vocabulary_,
            "feature_names": self.feature_names_,
            "idf": self.idf_,
            "doc_count": self.doc_count_
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=4)

    @classmethod
    def load(cls, filepath):
        """Loads vectorizer state from JSON."""
        with open(filepath, 'r', encoding='utf-8') as f:
            state = json.load(f)
        vec = cls(max_features=state["max_features"])
        vec.vocabulary_ = state["vocabulary"]
        vec.feature_names_ = state["feature_names"]
        vec.idf_ = state["idf"]
        vec.doc_count_ = state["doc_count"]
        return vec


class PurePythonNaiveBayes:
    """
    A pure Python implementation of a Multinomial Naive Bayes classifier.
    Designed to work on sparse vector outputs of PurePythonTFIDF.
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_priors_ = {}
        self.feature_log_probs_ = {} # {class_id: {word: log_prob}}
        self.classes_ = [0, 1]

    def fit(self, X, y):
        """
        Fits Multinomial Naive Bayes.
        X is a list of dicts (transformed by PurePythonTFIDF)
        y is a list of labels (0 or 1)
        """
        num_docs = len(y)
        class_counts = {0: 0, 1: 0}
        word_sums = {0: {}, 1: {}} # Accumulator for TF-IDF sums per class
        total_class_words = {0: 0.0, 1: 0.0}
        
        # Collect vocabulary from X
        all_words = set()
        for doc in X:
            all_words.update(doc.keys())
            
        for doc, label in zip(X, y):
            class_counts[label] += 1
            for word, val in doc.items():
                word_sums[label][word] = word_sums[label].get(word, 0.0) + val
                total_class_words[label] += val
                
        # Calculate Class Priors
        for c in self.classes_:
            self.class_priors_[c] = math.log((class_counts[c] + self.alpha) / (num_docs + len(self.classes_) * self.alpha))
            
        # Calculate Feature Likelihoods with Laplace Smoothing
        num_features = len(all_words)
        self.feature_log_probs_[0] = {}
        self.feature_log_probs_[1] = {}
        
        for word in all_words:
            for c in self.classes_:
                word_sum = word_sums[c].get(word, 0.0)
                # P(w | c) = (sum(tf-idf) + alpha) / (total_tf-idf_sum + alpha * num_features)
                prob = (word_sum + self.alpha) / (total_class_words[c] + self.alpha * num_features)
                self.feature_log_probs_[c][word] = math.log(prob)
                
        # Save fallback default for OOV words
        self.oov_log_probs_ = {}
        for c in self.classes_:
            self.oov_log_probs_[c] = math.log(self.alpha / (total_class_words[c] + self.alpha * num_features))
            
        return self

    def predict_proba(self, X):
        """Computes class probabilities."""
        probs = []
        for doc in X:
            # Score for class 0 and 1
            scores = {}
            for c in self.classes_:
                score = self.class_priors_[c]
                for word, val in doc.items():
                    log_prob = self.feature_log_probs_[c].get(word, self.oov_log_probs_[c])
                    # Weight by TF-IDF value
                    score += val * log_prob
                scores[c] = score
                
            # Log-sum-exp trick to prevent numerical instability
            max_score = max(scores.values())
            exp_scores = {c: math.exp(scores[c] - max_score) for c in self.classes_}
            sum_exp = sum(exp_scores.values())
            
            prob_dict = {c: exp_scores[c] / sum_exp for c in self.classes_}
            probs.append([prob_dict[0], prob_dict[1]])
        return probs

    def predict(self, X):
        """Predicts labels (0 or 1)."""
        probs = self.predict_proba(X)
        return [1 if p[1] >= 0.5 else 0 for p in probs]

    def explain(self, doc):
        """
        Computes log-odds local attribution.
        Log-odds contribution of word w = TF-IDF * (log P(w | Real) - log P(w | Fake))
        """
        explanation = {}
        for word, val in doc.items():
            log_prob_real = self.feature_log_probs_[1].get(word, self.oov_log_probs_[1])
            log_prob_fake = self.feature_log_probs_[0].get(word, self.oov_log_probs_[0])
            # Contribution: how much more likely this word is in Real than Fake, weighted by TF-IDF
            contrib = val * (log_prob_real - log_prob_fake)
            explanation[word] = contrib
        return explanation

    def save(self, filepath):
        """Saves model state to a JSON file."""
        state = {
            "alpha": self.alpha,
            "class_priors": self.class_priors_,
            "feature_log_probs": self.feature_log_probs_,
            "oov_log_probs": self.oov_log_probs_
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=4)

    @classmethod
    def load(cls, filepath):
        """Loads model state from JSON."""
        with open(filepath, 'r', encoding='utf-8') as f:
            state = json.load(f)
        model = cls(alpha=state["alpha"])
        model.class_priors_ = {int(k): v for k, v in state["class_priors"].items()}
        model.feature_log_probs_ = {int(k): v for k, v in state["feature_log_probs"].items()}
        model.oov_log_probs_ = {int(k): v for k, v in state["oov_log_probs"].items()}
        return model
