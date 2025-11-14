# --- 1. DÉFINITIONS DES SCHÉMAS JSON ---

_TOM_HYPOTHESIS_GENERATION_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["Belief", "Desire", "Intention", "Emotion", "Thought", "Unknown"]},
                    "description": {"type": "string"}
                },
                "required": ["type", "description"]
            }
        }
    },
    "required": ["hypotheses"]
}

_DOMAIN_PROBABILITY_SCHEMA = {
    "type": "object",
    "properties": {
        "probabilities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                },
                "required": ["id", "probability"]
            }
        }
    },
    "required": ["probabilities"]
}

_BASELINE_SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "polarity": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                    "evidence": {"type": "string"}
                },
                "required": ["name", "sentiment", "evidence"]
            }
        },
        "evidence": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "source": {"type": "string"}
    },
    "required": ["polarity", "intensity", "aspects", "evidence", "confidence", "source"]
}

_FULL_ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "polarity": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence": {"type": "string"},
        "aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                    "evidence": {"type": "string"}
                },
                "required": ["name", "sentiment"]
            }
        },
        "recommendation": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "drivers": {"type": "string"},
                "actions": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            },
            "required": ["summary", "drivers", "actions"]
        }
    },
    "required": ["polarity", "intensity", "confidence", "evidence", "aspects", "recommendation"]
}

# --- 2. PROMPTS POUR LES AGENTS ---

TOM_AGENT_PROMPTS = {
    "mental_state_hypothesis_generation": {
        "prompt": """
Generate {k} JSON hypotheses based on the user input.
For each hypothesis, provide ONLY the "type" (Belief, Desire, Intention, Emotion, or Thought) and "description" (the explanation).
Respond ONLY with the JSON.

[User Input]:
{u_t}

[Conversation History]:
{C_t}
""",
        "schema": _TOM_HYPOTHESIS_GENERATION_SCHEMA
    }
}

DOMAIN_AGENT_PROMPTS = {
    "conditional_probability": {
        "prompt": """
Evaluate plausibility (0.0-1.0) based on context.
ONLY JSON. NO EXPLANATIONS.
Follow this format example:
{{"probabilities": [{{"id": "hyp_1", "probability": 0.5}}, {{"id": "hyp_2", "probability": 0.9}}]}}

[User Input]:
{u_t}
[Conversation History]:
{C_t}
[Hypotheses to evaluate]:
{hypotheses_json}
""",
        "schema": _DOMAIN_PROBABILITY_SCHEMA
    },

    "prior_probability": {
        "prompt": """
Evaluate general plausibility (0.0-1.0).
ONLY JSON. NO EXPLANATIONS.
Follow this format example:
{{"probabilities": [{{"id": "hyp_1", "probability": 0.5}}, {{"id": "hyp_2", "probability": 0.9}}]}}

[Hypotheses to evaluate]:
{hypotheses_json}
""",
        "schema": _DOMAIN_PROBABILITY_SCHEMA
    },
    "constraint_refinement": "..." # Non utilisé dans cette version
}

# --- 3. PROMPTS EXTRA (POUR SENTIMENT.PY) ---

EXTRA_SENTIMENT_PROMPTS = {

    "BASELINE_SENTIMENT_JSON": {
        "prompt": """
Sentiment analysis. ONLY JSON. NO EXPLANATIONS.
Follow this format example:
{{"polarity": "negative", "intensity": 0.8, "confidence": 0.9, "aspects": [{{"name": "battery", "sentiment": "negative", "evidence": "dies fast"}}], "evidence": "The battery dies fast", "source": "baseline"}}

[User Input]:
{u_t}

[Conversation History]:
{C_t}
""",
        "schema": _BASELINE_SENTIMENT_SCHEMA
    },

    "FULL_ANALYSIS_JSON": {
        "prompt": """
Full JSON sentiment analysis. Respond in ENGLISH.
Your task is to:
1.  **Analyze and weigh** the raw hypotheses in [Pre-generated Hypotheses].
2.  Based on this analysis, determine the final "polarity", "intensity", "confidence", and "evidence".
3.  Extract all relevant "aspects".
4.  Generate a "recommendation" (summary, drivers, actions).

DO NOT add explanations. Produce ONLY the JSON.

[User Input]:
{u_t}

[Conversation History]:
{C_t}

[Pre-generated Hypotheses]:
{hypotheses_json}
""",
        "schema": _FULL_ANALYSIS_SCHEMA
    }
}