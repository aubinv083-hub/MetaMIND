# Configuration settings for Metamind system
import os

# --- Configuration LLM (Version Gemini) ---
LLM_CONFIG = {
    # Utilise la variable d'environnement GEMINI_API_KEY
    "api_key": os.getenv("GEMINI_API_KEY"),
    "model_name": "gemini-1.5-flash",
    "temperature": 0.1,
    "max_tokens": 4096 # Limite par défaut pour les appels (ex: ToM, Domain)
}

# --- Configuration des Agents ---

# ToM Agent settings
TOM_AGENT_CONFIG = {
    "hypothesis_count_k": 3,
    "target_diversity": 0.4,
    "evidence_threshold": "medium-high"
}

# Domain Agent settings
DOMAIN_AGENT_CONFIG = {
    "lambda_weight": 0.6, # Nom corrigé (lambda est un mot-clé)
    "epsilon": 1e-10  # Small constant to avoid log(0)
}

# Social Memory settings
SOCIAL_MEMORY_CONFIG = {
    "memory_decay_rate": 0.05,
    "max_memory_items": 100
}

# --- Configuration Heuristique (Fallback) ---

# Mental state types
MENTAL_STATE_TYPES = ["Belief", "Desire", "Intention", "Emotion", "Thought"]

# Sentiment analysis cues and weights
SENTIMENT_CUES = {
    "positive": [
        "love", "like", "great", "good", "amazing", "fantastic", "happy", "satisfied",
        "enjoy", "fast", "reliable", "recommend", "improve", "useful"
    ],
    "negative": [
        "hate", "dislike", "bad", "terrible", "awful", "angry", "frustrated",
        "annoy", "issue", "problem", "bug", "broken", "slow", "expensive",
        "cancel", "return", "switch"
    ],
    "emotion": {
        "positive": ["happy", "pleased", "excited", "satisfied", "delighted"],
        "negative": ["angry", "upset", "sad", "annoyed", "frustrated", "disappointed"]
    },
    "intention": {
        "positive": ["buy", "upgrade", "renew", "recommend", "subscribe"],
        "negative": ["cancel", "return", "quit", "switch", "churn"]
    },
    "belief": {
        "positive": ["is great", "works well", "fast", "reliable", "intuitive"],
        "negative": ["is broken", "buggy", "slow", "confusing", "hard to use"]
    }
}

SENTIMENT_WEIGHTS = {
    "base_positive_cue": 0.5,
    "base_negative_cue": 0.5,
    "emotion_positive": 0.4,
    "emotion_negative": 0.4,
    "intention_positive": 0.3,
    "intention_negative": 0.3,
    "belief_positive": 0.3,
    "belief_negative": 0.3,
    "desire_neg_prior": 0.2
}

# --- Configuration du Dataset (pour l'interface) ---
DATASET_CONFIG = {
    # Chemin vers le CSV utilisé par l'interface Streamlit (pour le sélecteur)
    "reviews_csv_path": "data/clean/SamsungS25FE.csv",
    # Séparateur pour ce CSV
    "reviews_csv_sep": ";",
    # Ligne d'en-tête (0 = première ligne, 1 = deuxième ligne)
    "reviews_csv_header": 1
}