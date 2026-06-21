import re

# Clickbait keywords and patterns
CLICKBAIT_PATTERNS = [
    r"\byou won't believe\b",
    r"\bshocking truth\b",
    r"\bmind-blowing\b",
    r"\bwhat happens next\b",
    r"\bwill blow your mind\b",
    r"\bsecret they don't want you to know\b",
    r"\bgo viral\b",
    r"\bsee details\b",
    r"\bthis is why\b",
    r"\bthis one simple trick\b",
    r"\bmake you cry\b",
    r"\bwe need to talk about\b",
    r"\bcan we talk about\b",
    r"\bshocks the world\b",
    r"\bcompletely changes everything\b",
    r"\bthe real reason\b",
    r"\bproof that\b"
]

# Emotional, loaded, or sensational words
EMOTIONAL_WORDS = {
    "horrific", "devastating", "miracle", "insane", "furious", "chaos", "panic", "collapse", 
    "conspiracy", "scandal", "exposed", "shameful", "disgusting", "terrible", "amazing", 
    "incredible", "unbelievable", "nonsense", "liar", "lies", "crooked", "scam", "corrupt", 
    "bombshell", "outrage", "slammed", "blast", "destroy", "epic", "huge", "vicious"
}

# Factual grounding words and attributions
FACTUAL_INDICATORS = [
    r"\baccording to\b",
    r"\bspokesperson\b",
    r"\breported by\b",
    r"\bconfirmed that\b",
    r"\bstated in\b",
    r"\bannounced on\b",
    r"\bpublished in\b",
    r"\bdata shows\b",
    r"\bresearchers at\b",
    r"\bofficial sources\b",
    r"\bdocuments show\b"
]

def calculate_trust_score(title, text, prediction, confidence):
    """
    Calculates a trust score from 0 to 100 and returns the score along with reasons.
    - Clickbait check (max deduction -25)
    - Emotional/Sensational check (max deduction -25)
    - Factual attribution check (max bonus +25)
    - Formatting check (max deduction -10)
    - Model Confidence weight (max weight 25)
    """
    score = 50  # Start in the middle
    reasons = []
    highlights = []  # Words/phrases to highlight in UI

    title_lower = title.lower() if title else ""
    text_lower = text.lower() if text else ""
    full_text = f"{title_lower} \n {text_lower}"

    # 1. Clickbait check (Title & Text)
    clickbait_matches = []
    for pattern in CLICKBAIT_PATTERNS:
        matches = re.findall(pattern, title_lower) + re.findall(pattern, text_lower[:200]) # check start of text too
        if matches:
            clickbait_matches.extend(matches)
            
    if clickbait_matches:
        deduction = min(25, len(clickbait_matches) * 15)
        score -= deduction
        reasons.append(f"Suspicious clickbait phrasing detected (-{deduction} pts)")
        # Add to highlights list
        for match in set(clickbait_matches):
            highlights.append({"text": match, "type": "clickbait"})
    else:
        score += 5
        reasons.append("Headline structure is professional and non-clickbait (+5 pts)")

    # 2. Emotional/Sensational Wording check
    text_words = re.findall(r'\b[a-zA-Z]+\b', text_lower)
    title_words = re.findall(r'\b[a-zA-Z]+\b', title_lower)
    
    emotional_matches = [w for w in text_words + title_words if w in EMOTIONAL_WORDS]
    
    if emotional_matches:
        deduction = min(25, len(set(emotional_matches)) * 4)
        score -= deduction
        reasons.append(f"Sensational or emotionally charged language detected (-{deduction} pts)")
        for match in set(emotional_matches):
            highlights.append({"text": match, "type": "emotional"})
    else:
        score += 5
        reasons.append("Language is neutral and objective (+5 pts)")

    # 3. Factual Attribution and Evidence
    factual_matches = []
    for indicator in FACTUAL_INDICATORS:
        matches = re.findall(indicator, text_lower)
        if matches:
            factual_matches.extend(matches)
            
    # Count numbers and quotes as factual indicators
    number_count = len(re.findall(r'\b\d+(?:[\.,]\d+)?\b', text))
    quote_count = len(re.findall(r'["\']', text))
    
    factual_score = 0
    if factual_matches:
        factual_score += min(15, len(set(factual_matches)) * 5)
    if number_count >= 3:
        factual_score += 5
    if quote_count >= 2:
        factual_score += 5
        
    score += factual_score
    if factual_score > 0:
        reasons.append(f"Strong evidence of factual attributions, citations, or numbers (+{factual_score} pts)")
    else:
        score -= 10
        reasons.append("Low density of numbers, dates, or source citations (-10 pts)")

    # 4. Formatting and Capitalization
    # Check for excessive exclamation marks or question marks
    punc_matches = len(re.findall(r'[!?]{2,}', text))
    # Check for all-caps words (ignoring short acronyms like US, UN, UK, Trump, etc. and checking words >= 4 chars)
    all_caps_words = [w for w in re.findall(r'\b[A-Z]{4,}\b', text) if w not in ["HTML", "JSON", "HTTP", "NEWS"]]
    
    formatting_deduction = 0
    if punc_matches > 0:
        formatting_deduction += 5
    if len(all_caps_words) >= 2:
        formatting_deduction += 5
        for w in all_caps_words[:10]:
            highlights.append({"text": w.lower(), "type": "sensational"})
            
    if formatting_deduction > 0:
        score -= formatting_deduction
        reasons.append(f"Unprofessional formatting (caps lock or excess exclamation marks) (-{formatting_deduction} pts)")

    # 5. Machine Learning Model Alignment
    # prediction can be "Real" or "Fake"
    # confidence is the model's confidence in that prediction (0.0 to 1.0)
    # If prediction is Real, we add up to 25 points based on confidence.
    # If prediction is Fake, we subtract up to 25 points based on confidence.
    ml_contribution = 0
    if prediction == "Real News" or prediction == "Real":
        ml_contribution = int(confidence * 25)
        score += ml_contribution
        reasons.append(f"AI classifier validates article as highly likely real (+{ml_contribution} pts)")
    else:
        ml_contribution = int(confidence * 25)
        score -= ml_contribution
        reasons.append(f"AI classifier flagged content as likely fabricated (-{ml_contribution} pts)")

    # Bound score between 0 and 100
    score = max(0, min(100, score))
    
    return {
        "score": score,
        "reasons": reasons,
        "highlights": highlights
    }
