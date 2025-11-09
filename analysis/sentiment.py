from typing import Any, Dict, List, Tuple, Optional
import math
import json
from llm_interface.base_llm import BaseLLM
from prompts.prompt_templates import EXTRA_SENTIMENT_PROMPTS
from utils.helpers import parse_json_from_string
from config import SENTIMENT_CUES, SENTIMENT_WEIGHTS, TOM_AGENT_CONFIG, DOMAIN_AGENT_CONFIG
from agents import ToMAgent, DomainAgent
from memory import SocialMemory

def _normalize_weights(values: List[float]) -> List[float]:
    total = sum(values)
    if total <= 0:
        return [1.0 / len(values)] * len(values) if values else []
    return [v / total for v in values]



def heuristic_sentiment_from_hypotheses(hypotheses: List[Dict[str, Any]]) -> Tuple[str, float]:
    """
    Deterministic fallback sentiment from ToM/Domain hypotheses using config-driven
    cues and weights. Returns (polarity, confidence).
    """
    if not hypotheses:
        return "neutral", 0.4

    # Normalize weights using score if available, else p_cond
    weights: List[float] = []
    for h in hypotheses:
        try:
            w = float(h.get("score", h.get("p_cond", 0.5)))
        except Exception:
            w = 0.5
        weights.append(max(0.0, w))
    norm_weights = _normalize_weights(weights)

    # Cues from config
    base_pos = [c.lower() for c in SENTIMENT_CUES.get("positive", [])]
    base_neg = [c.lower() for c in SENTIMENT_CUES.get("negative", [])]
    emo_pos = [c.lower() for c in SENTIMENT_CUES.get("emotion", {}).get("positive", [])]
    emo_neg = [c.lower() for c in SENTIMENT_CUES.get("emotion", {}).get("negative", [])]
    int_pos = [c.lower() for c in SENTIMENT_CUES.get("intention", {}).get("positive", [])]
    int_neg = [c.lower() for c in SENTIMENT_CUES.get("intention", {}).get("negative", [])]
    bel_pos = [c.lower() for c in SENTIMENT_CUES.get("belief", {}).get("positive", [])]
    bel_neg = [c.lower() for c in SENTIMENT_CUES.get("belief", {}).get("negative", [])]

    # Weights from config
    w_base_pos = float(SENTIMENT_WEIGHTS.get("base_positive_cue", 0.5))
    w_base_neg = float(SENTIMENT_WEIGHTS.get("base_negative_cue", 0.5))
    w_emo_pos = float(SENTIMENT_WEIGHTS.get("emotion_positive", 0.4))
    w_emo_neg = float(SENTIMENT_WEIGHTS.get("emotion_negative", 0.4))
    w_int_pos = float(SENTIMENT_WEIGHTS.get("intention_positive", 0.3))
    w_int_neg = float(SENTIMENT_WEIGHTS.get("intention_negative", 0.3))
    w_bel_pos = float(SENTIMENT_WEIGHTS.get("belief_positive", 0.3))
    w_bel_neg = float(SENTIMENT_WEIGHTS.get("belief_negative", 0.3))
    w_desire_prior_neg = float(SENTIMENT_WEIGHTS.get("desire_neg_prior", 0.2))

    pos = 0.0
    neg = 0.0

    for h, w in zip(hypotheses, norm_weights):
        t = str(h.get("type", "Unknown")).lower()
        expl = str(h.get("explanation", "")).lower()

        if t == "desire":
            neg += w_desire_prior_neg * w
        if t == "emotion":
            if any(k in expl for k in emo_pos):
                pos += w_emo_pos * w
            if any(k in expl for k in emo_neg):
                neg += w_emo_neg * w
        elif t == "intention":
            if any(k in expl for k in int_pos):
                pos += w_int_pos * w
            if any(k in expl for k in int_neg):
                neg += w_int_neg * w
        elif t == "belief":
            if any(k in expl for k in bel_pos):
                pos += w_bel_pos * w
            if any(k in expl for k in bel_neg):
                neg += w_bel_neg * w

        if any(k in expl for k in base_pos):
            pos += w_base_pos * w
        if any(k in expl for k in base_neg):
            neg += w_base_neg * w

    gap = pos - neg
    mag = max(pos, neg)
    if abs(gap) < 0.1:
        return "neutral", min(1.0, 0.5 + 0.3 * mag)
    if gap > 0:
        return "positive", min(1.0, 0.6 + 0.3 * pos)
    return "negative", min(1.0, 0.6 + 0.3 * neg)

def _format_context(context: List[Dict[str, str]]) -> str:
    if not context:
        return "No previous conversation history."
    return "\n".join(f"{t.get('speaker','Unknown')}: {t.get('utterance','')}" for t in context)

def _top_k_hypotheses(hypotheses: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    if not hypotheses:
        return []
    def key(h):
        return float(h.get("score", h.get("p_cond", 0.0)))
    return sorted(hypotheses, key=key, reverse=True)[:k]


def _safe_float_convert(value: Any, default: float = 0.5) -> float:
    """
    Convertit en toute sécurité une valeur (qui peut être un str, float, int) en float.
    Traduit "high", "medium", "low" en chiffres.
    """
    if isinstance(value, (float, int)):
        return float(value)

    if isinstance(value, str):
        value_lower = value.lower().strip().strip('"')  # Nettoie aussi les guillemets cassés

        # Tente une conversion directe (ex: "0.8")
        try:
            return float(value_lower)
        except ValueError:
            # Gère les mots (ex: "high")
            if value_lower == "high":
                return 0.9
            if value_lower == "medium":
                return 0.6
            if value_lower == "low":
                return 0.3

    # Fallback pour None ou des types inconnus
    return default


def generate_full_analysis_with_llm(
        llm: BaseLLM,
        user_input: str,
        conversation_context: List[Dict[str, str]],
        hypotheses: List[Dict[str, Any]],
        max_retries: int = 1
) -> Optional[Dict[str, Any]]:
    """
    Appel LLM unique pour générer la synthèse, les aspects ET la recommandation.
    MAJ : Utilise _safe_float_convert pour "intensity" et "confidence".
    """
    C_t = _format_context(conversation_context)
    top_hypotheses = _top_k_hypotheses(hypotheses)
    hypotheses_json = json.dumps(top_hypotheses, indent=2)

    prompt_info = EXTRA_SENTIMENT_PROMPTS["FULL_ANALYSIS_JSON"]
    prompt_template = prompt_info["prompt"]
    schema = prompt_info["schema"]

    prompt = prompt_template.format(
        u_t=user_input,
        C_t=C_t,
        hypotheses_json=hypotheses_json
    )

    last_text = None
    for _ in range(max_retries + 1):
        last_text = llm.generate(prompt, response_schema=schema, temperature=0.3, max_tokens=8192)  # Gardez 8192 ici
        parsed = parse_json_from_string(last_text)

        if not isinstance(parsed, dict):
            print(f"[Metamind] Failed to parse full analysis, response was not a dict. Response: {last_text}")
            continue

        # --- DÉBUT DE LA LOGIQUE DE PARSING ROBUSTE V2 ---

        # Le LLM imbrique parfois sa réponse dans "sentiment_analysis".
        # Nous définissons le dictionnaire "racine" à analyser.
        analysis_root = parsed
        if "sentiment_analysis" in parsed and isinstance(parsed["sentiment_analysis"], dict):
            analysis_root = parsed["sentiment_analysis"]
            print("[Metamind] Note: LLM nested response in 'sentiment_analysis' key. Adapting.")

        def find_key(d, keys):
            for k in keys:
                if k in d:
                    return d[k]
            return None

        # Cherche les clés dans la racine d'analyse (qui peut être 'parsed' ou 'parsed["sentiment_analysis"]')
        polarity = find_key(analysis_root, ["polarity", "polarite"])
        raw_intensity = find_key(analysis_root, ["intensity"])
        raw_confidence = find_key(analysis_root, ["confidence"])
        evidence = find_key(analysis_root, ["evidence"])

        # Les aspects et la recommandation sont parfois à la racine principale ('parsed')
        # même si le reste est imbriqué. Nous vérifions les deux niveaux.
        aspects = find_key(parsed, ["aspects", "aspect_extraction"])
        if aspects is None:  # S'ils ne sont pas à la racine, vérifiez à l'intérieur de 'sentiment_analysis'
            aspects = find_key(analysis_root, ["aspects", "aspect_extraction"])

        reco = find_key(parsed, ["recommendation"])
        if reco is None:  # Idem
            reco = find_key(analysis_root, ["recommendation"])

        # Si on a trouvé les 3 clés
        if polarity and aspects is not None and reco:
            print("[Metamind] Note: LLM returned data, adapting to internal schema.")

            # Utiliser notre nouvelle fonction "anti-crash"
            intensity_float = _safe_float_convert(raw_intensity, 0.5)
            confidence_float = _safe_float_convert(raw_confidence, 0.5)
            evidence_str = str(evidence) if evidence else "N/A"  # S'assurer que evidence n'est pas None

            return {
                "polarity": str(polarity),
                "intensity": intensity_float,
                "confidence": confidence_float,
                "evidence": evidence_str,
                "aspects": aspects if isinstance(aspects, list) else [],
                "recommendation": reco if isinstance(reco, dict) else {
                    "summary": "N/A", "drivers": "N/A", "actions": []
                }
            }

        # --- FIN DE LA LOGIQUE DE PARSING ROBUSTE V2 ---

        prompt = prompt + "\nReminder: Return ONLY valid JSON."

    print(f"[Metamind] Failed to parse full analysis. Last response: {last_text}")
    return None

# Dans analysis/sentiment.py, fonction extract_aspects_with_llm
# Dans sentiment.py
# Dans analysis/sentiment.py

def metamind_sentiment_json(
        llm: BaseLLM,
        user_input: str,
        conversation_context: List[Dict[str, str]],
        # NOUS SUPPRIMONS L'ARGUMENT 'hypotheses' - il sera généré ici
) -> Dict[str, Any]:
    """
    Pipeline MetaMind de bout en bout, AVEC le DomainAgent robuste.
    """

    # --- ÉTAPE 0: Initialisation des agents ---
    try:
        social_memory = SocialMemory(llm_interface=llm)
        tom_agent = ToMAgent(config=TOM_AGENT_CONFIG, llm_interface=llm, social_memory_interface=social_memory)
        domain_agent = DomainAgent(config=DOMAIN_AGENT_CONFIG, llm_interface=llm, social_memory_interface=social_memory)
    except Exception as e:
        print(f"[Metamind] CRITICAL: Failed to initialize agents: {e}")
        # Fallback si l'initialisation échoue
        return {
            "polarity": "neutral", "intensity": 0.5, "aspects": [],
            "evidence": "Agent initialization failed.", "confidence": 0.1,
            "source": "metamind_init_failure", "recommendation": {}
        }

    # --- ÉTAPE 1: ToMAgent (Génération) ---
    tom_hypotheses = []
    try:
        tom_hypotheses = tom_agent.process(user_input=user_input, conversation_context=conversation_context) or []
        if not tom_hypotheses:
            print("[Metamind] ToMAgent produced no hypotheses. Continuing to fallback.")
        else:
            print(f"[Metamind] ToMAgent generated {len(tom_hypotheses)} hypotheses.")
    except Exception as e:
        print(f"[Metamind] Error during ToMAgent processing: {e}")
        tom_hypotheses = []

    # --- ÉTAPE 2: DomainAgent (Notation) ---
    domain_hypotheses = []
    if tom_hypotheses:  # N'exécutez que si l'étape 1 a réussi
        try:
            domain_hypotheses = domain_agent.process(tom_hypotheses, user_input, conversation_context)
            print(f"[Metamind] DomainAgent scored {len(domain_hypotheses)} hypotheses.")
        except Exception as e:
            print(f"[Metamind] Error during DomainAgent processing: {e}")
            # En cas d'échec du DomainAgent, nous gardons les hypothèses brutes du ToM
            domain_hypotheses = tom_hypotheses
    else:
        print("[Metamind] Skipping DomainAgent (no ToM hypotheses).")

    # 'domain_hypotheses' contient maintenant les hypothèses (notées si DomainAgent a réussi)

    # --- ÉTAPE 3: Calcul de l'heuristique (Fallback) ---
    # Utilise maintenant les hypothèses potentiellement notées
    pol, conf0 = heuristic_sentiment_from_hypotheses(domain_hypotheses)

    # --- ÉTAPE 4: Tenter l'appel LLM unique "Final" (Synthèse) ---
    # Il reçoit maintenant les hypothèses NOTÉES par le DomainAgent
    full_result = generate_full_analysis_with_llm(
        llm, user_input, conversation_context, domain_hypotheses, max_retries=1
    )

    # --- ÉTAPE 5: Traiter le résultat (inchangé) ---
    if full_result:
        # L'appel LLM a réussi !
        full_result["source"] = "metamind_full (with DomainAgent)"
        llm_conf = float(full_result.get("confidence", 0.6))
        # La confiance est le max de l'heuristique ou du LLM
        full_result["confidence"] = max(llm_conf, conf0)
        full_result.setdefault("aspects", [])
        full_result.setdefault("recommendation", {
            "summary": "N/A", "drivers": "N/A", "actions": []
        })
        full_result["domain_hypotheses"] = domain_hypotheses  # Important pour l'analyse de l'interface

        return full_result

        # --- FALLBACK (si l'étape 4 échoue) ---
    print("[Metamind] Full LLM analysis failed. Returning heuristic fallback.")
    return {
        "polarity": pol,
        "intensity": 0.6 if pol != "neutral" else 0.5,
        "aspects": [],  # Important : reste vide
        "evidence": "Heuristic fallback from hypotheses (LLM analysis failed).",
        "confidence": conf0,
        "source": "metamind_heuristic (with DomainAgent)",
        "recommendation": {
            "summary": "LLM analysis failed, using heuristic polarity.",
            "drivers": f"Heuristic sentiment: {pol}",
            "actions": ["Review manually: LLM analysis failed to generate insights."]
        },
        "domain_hypotheses": domain_hypotheses  # <-- AJOUTEZ CETTE LIGNE
    }
