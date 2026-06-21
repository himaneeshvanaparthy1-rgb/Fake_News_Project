import re
import math

# A basic set of stopwords to filter out for keyword extraction
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't", 'said', 'would', 'could', 'also',
    'new', 'one', 'two', 'also', 'first', 'last', 'u', 'us', 'news'
}

# Positive and negative word lists for basic native sentiment analysis fallback
POSITIVE_WORDS = {
    'agree', 'alliance', 'approve', 'achievement', 'active', 'admire', 'benefit', 'best', 'better', 
    'boost', 'breakthrough', 'care', 'celebrate', 'certain', 'champion', 'clean', 'clear', 'comfort', 
    'cooperation', 'correct', 'courage', 'create', 'decisive', 'defend', 'delight', 'dignity', 'ease', 
    'easy', 'effective', 'efficient', 'encourage', 'enjoy', 'excellent', 'fair', 'faith', 'famous', 
    'fantastic', 'favor', 'favorable', 'fine', 'free', 'friend', 'friendly', 'gain', 'glad', 'good', 
    'great', 'growth', 'happy', 'healthy', 'help', 'honest', 'honor', 'hope', 'improve', 'improvement', 
    'innovative', 'inspire', 'integrity', 'intellectual', 'intelligence', 'joy', 'justice', 'kind', 
    'lead', 'leader', 'love', 'loyal', 'marvelous', 'merit', 'nice', 'opportunity', 'optimism', 'perfect', 
    'pleasant', 'please', 'pleasure', 'popular', 'positive', 'praise', 'precious', 'progress', 'promising', 
    'protect', 'proud', 'quality', 'real', 'recommend', 'recovery', 'reform', 'respect', 'responsible', 
    'right', 'safe', 'safety', 'satisfy', 'secure', 'security', 'share', 'smart', 'smile', 'smooth', 
    'solve', 'solution', 'special', 'splendid', 'stable', 'strength', 'strong', 'success', 'successful', 
    'support', 'supreme', 'sure', 'trust', 'truth', 'value', 'victory', 'warm', 'wealth', 'well', 'win', 
    'wisdom', 'wonderful', 'worthy'
}

NEGATIVE_WORDS = {
    'abuse', 'accuse', 'against', 'aggression', 'alarm', 'alien', 'allegation', 'altercation', 
    'angry', 'annoy', 'anxiety', 'arrest', 'assault', 'attack', 'bad', 'bankrupt', 'barrier', 
    'betray', 'blame', 'block', 'bomb', 'break', 'brutal', 'burden', 'cancer', 'casualty', 
    'catastrophe', 'chaos', 'charge', 'cheat', 'clash', 'collapse', 'collision', 'complaint', 
    'concern', 'conflict', 'confront', 'conspiracy', 'corrupt', 'corruption', 'crime', 'crisis', 
    'critic', 'criticize', 'cruel', 'damage', 'danger', 'dangerous', 'dead', 'death', 'deceit', 
    'defeat', 'defect', 'defecit', 'delinquent', 'demolish', 'deny', 'deplorable', 'depress', 
    'deprived', 'destroy', 'destructive', 'detain', 'devastate', 'disadvantage', 'disagree', 
    'disappointment', 'disaster', 'disastrous', 'discriminate', 'disease', 'disgrace', 'disgusted', 
    'dishonest', 'dislike', 'dismay', 'disorder', 'dispute', 'disrupt', 'distress', 'doubt', 
    'dread', 'drug', 'evil', 'fail', 'failure', 'fake', 'false', 'fatal', 'fear', 'fight', 
    'flee', 'force', 'fraud', 'furious', 'grief', 'guilt', 'guilty', 'harm', 'hate', 'hostile', 
    'hurt', 'illegal', 'illness', 'impeach', 'incident', 'infect', 'inflation', 'injury', 
    'injustice', 'insane', 'instability', 'insult', 'interfere', 'intimidate', 'invasion', 
    'investigate', 'jail', 'kill', 'killer', 'lawsuit', 'leak', 'liar', 'lie', 'limit', 
    'loss', 'mad', 'malice', 'manipulate', 'misery', 'misleading', 'murder', 'negative', 
    'nonsense', 'offend', 'offensive', 'opponent', 'oppose', 'outrage', 'pain', 'panic', 
    'penalty', 'persecute', 'pessimism', 'poison', 'poverty', 'prison', 'protest', 'punish', 
    'questionable', 'radical', 'rape', 'rebel', 'refuse', 'reject', 'resign', 'retaliate', 
    'riot', 'risk', 'rob', 'ruin', 'sad', 'scandal', 'scare', 'scream', 'severe', 'shame', 
    'shock', 'sick', 'sinister', 'slam', 'slaughter', 'steal', 'stress', 'strike', 'suffer', 
    'suspicious', 'tension', 'terror', 'terrorism', 'threat', 'threaten', 'tragedy', 'tragic', 
    'trouble', 'ugly', 'unacceptable', 'unfortunate', 'unhappy', 'unjust', 'unlawful', 'unstable', 
    'unusual', 'victim', 'vicious', 'violate', 'violence', 'violent', 'war', 'waste', 'weak', 
    'weapon', 'worry', 'worse', 'worst', 'wreck', 'wrong'
}

def count_syllables(word):
    """Simple heuristic to count syllables in a word."""
    word = word.lower().strip(".:;!?,-_\"'")
    if not word:
        return 0
    
    # Syllable heuristics
    vowels = "aeiouy"
    count = 0
    prev_char_is_vowel = False
    
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_char_is_vowel:
            count += 1
        prev_char_is_vowel = is_vowel
        
    if word.endswith("e"):
        count -= 1
    if word.endswith("le") and len(word) > 2 and word[-3] not in vowels:
        count += 1
    if count == 0:
        count = 1
        
    return count

def analyze_readability(text):
    """Calculates Flesch Reading Ease and Flesch-Kincaid Grade Level."""
    if not text or len(text.strip()) == 0:
        return {"reading_ease": 100, "grade_level": 0, "label": "Very Easy"}
        
    # Segment sentences and words
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    num_sentences = max(1, len(sentences))
    
    words = [w.strip() for w in re.findall(r'\b[a-zA-Z]+\b', text)]
    num_words = max(1, len(words))
    
    num_syllables = sum(count_syllables(w) for w in words)
    
    # Flesch Reading Ease Formula
    # 206.835 - 1.015 * (words/sentences) - 84.6 * (syllables/words)
    reading_ease = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (num_syllables / num_words)
    reading_ease = max(0, min(100, reading_ease))
    
    # Flesch-Kincaid Grade Level Formula
    # 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
    grade_level = 0.39 * (num_words / num_sentences) + 11.8 * (num_syllables / num_words) - 15.59
    grade_level = max(0, grade_level)
    
    # Interpret Reading Ease
    if reading_ease >= 90:
        label = "5th Grade (Very Easy)"
    elif reading_ease >= 80:
        label = "6th Grade (Easy)"
    elif reading_ease >= 70:
        label = "7th Grade (Fairly Easy)"
    elif reading_ease >= 60:
        label = "8th-9th Grade (Standard)"
    elif reading_ease >= 50:
        label = "High School (Fairly Difficult)"
    elif reading_ease >= 30:
        label = "College (Difficult)"
    else:
        label = "College Graduate (Very Confusing)"
        
    return {
        "reading_ease": round(reading_ease, 2),
        "grade_level": round(grade_level, 2),
        "label": label
    }

def analyze_sentiment(text):
    """Calculates a simple sentiment score using native word counts or NLTK VADER if available."""
    text_lower = text.lower()
    words = re.findall(r'\b[a-zA-Z]+\b', text_lower)
    if not words:
        return 0.0
        
    pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
    neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)
    
    total = pos_count + neg_count
    if total == 0:
        return 0.0
        
    # Compound sentiment approximation (-1.0 to +1.0)
    sentiment = (pos_count - neg_count) / total
    return round(sentiment, 2)

def extract_keywords(text, top_n=8):
    """Extracts top keywords using simple term-frequency filtered by stop-words."""
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    filtered_words = [w for w in words if w not in STOPWORDS]
    
    freq = {}
    for w in filtered_words:
        freq[w] = freq.get(w, 0) + 1
        
    sorted_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [k for k, v in sorted_keywords[:top_n]]

def extract_entities(text):
    """
    Extracts entities (People, Orgs, Locations, Money, Dates) 
    using SpaCy if available, with a custom native regex tagger as a fallback.
    """
    # Attempt spaCy NER
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
            doc = nlp(text)
            entities = []
            for ent in doc.ents:
                if ent.label_ in ["PERSON", "ORG", "GPE", "MONEY", "DATE"]:
                    entities.append({"text": ent.text, "label": ent.label_})
            # Remove duplicates
            unique_ents = []
            seen = set()
            for ent in entities:
                key = (ent["text"].lower(), ent["label"])
                if key not in seen:
                    seen.add(key)
                    unique_ents.append(ent)
            return unique_ents[:15]
        except Exception:
            pass  # Fallback to custom NER
    except ImportError:
        pass

    # Custom native pattern-based entity extraction fallback
    entities = []
    seen = set()
    
    # 1. Money/Currency Entity Extraction
    money_matches = re.findall(r'(\$\d+(?:\.\d+)?\s*(?:million|billion|trillion|percent)?|\b\d+\s*(?:dollars|euros|pounds)\b)', text)
    for match in money_matches:
        val = match.strip()
        if val.lower() not in seen:
            seen.add(val.lower())
            entities.append({"text": val, "label": "MONEY"})
            
    # 2. Date Entity Extraction
    date_matches = re.findall(r'(\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}(?:, \d{4})?|\b\d{4}\b)', text)
    for match in date_matches:
        val = match.strip()
        if len(val) > 2 and val.lower() not in seen:
            seen.add(val.lower())
            entities.append({"text": val, "label": "DATE"})
            
    # 3. Organizations and Locations Heuristic
    # Find sequences of capitalized words that might be entities (skipping start of sentence to reduce false positives)
    # Match sequences like "New York Times", "United States", "White House", etc.
    sentences = re.split(r'[.!?]+', text)
    for sent in sentences:
        sent = sent.strip()
        # Find matches of capitalized words in the middle of sentences
        words = sent.split()
        if len(words) < 2:
            continue
            
        i = 1
        while i < len(words):
            word = words[i]
            # Strip punctuation
            clean_word = word.strip(".,;:!?()\"'-")
            
            # If word is capitalized
            if clean_word and clean_word[0].isupper() and clean_word.lower() not in STOPWORDS:
                # Try to group consecutive capitalized words
                group = [clean_word]
                j = i + 1
                while j < len(words):
                    next_word = words[j].strip(".,;:!?()\"'-")
                    if next_word and next_word[0].isupper() and next_word.lower() not in STOPWORDS:
                        group.append(next_word)
                        j += 1
                    else:
                        break
                
                entity_text = " ".join(group)
                i = j  # Skip forward
                
                if entity_text.lower() not in seen and len(entity_text) > 3:
                    seen.add(entity_text.lower())
                    # Guess label: check for keywords
                    org_keywords = ["corp", "inc", "co", "ltd", "association", "university", "party", "senate", "house", "department", "reuters", "times", "news", "commission", "union", "police", "court"]
                    gpe_keywords = ["state", "city", "country", "china", "russia", "america", "syria", "korea", "iran", "iraq", "london", "washington", "moscow", "beijing", "paris"]
                    
                    label = "ORG"
                    if any(k in entity_text.lower() for k in gpe_keywords):
                        label = "GPE"
                    elif any(k in entity_text.lower() for k in org_keywords):
                        label = "ORG"
                    else:
                        # If simple capitalize and no clear indicators, label as PERSON
                        label = "PERSON"
                    
                    entities.append({"text": entity_text, "label": label})
            i += 1
            
    return entities[:15]

def get_nlp_metrics(text):
    """Runs the complete NLP analytical pipeline on a text."""
    words = re.findall(r'\b\w+\b', text)
    word_count = len(words)
    
    readability = analyze_readability(text)
    sentiment = analyze_sentiment(text)
    keywords = extract_keywords(text)
    entities = extract_entities(text)
    
    return {
        "word_count": word_count,
        "readability_score": readability["reading_ease"],
        "readability_grade": readability["grade_level"],
        "readability_label": readability["label"],
        "sentiment_score": sentiment,
        "keywords": keywords,
        "entities": entities
    }
