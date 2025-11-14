import pandas as pd
import sys
import time
import json
from tqdm import tqdm
from typing import Any, Dict, List
import streamlit as st

# --- Importez vos modules (version Gemini) ---
from config import LLM_CONFIG, TOM_AGENT_CONFIG, DOMAIN_AGENT_CONFIG, DATASET_CONFIG
from llm_interface import GeminiLLM
from agents import ToMAgent, DomainAgent
from memory import SocialMemory
# Importez les pipelines complètes (version Gemini)
from analysis.sentiment import metamind_sentiment_json
from baselines.raw_sentiment import baseline_sentiment_json
from llm_interface.base_llm import BaseLLM


# --- Fonctions de chargement du LLM (version Gemini) ---

def ensure_api_key(config: Dict[str, Any]) -> None:
    api_key = config.get("api_key")
    if not api_key or api_key in {"your_api_key_here", "replace_me"}:
        raise ValueError(
            "Clé API Gemini manquante. Définissez la variable d'environnement GEMINI_API_KEY ou mettez à jour config.py."
        )


@st.cache_resource
def load_llm() -> BaseLLM:
    """Charge l'instance LLM."""
    try:
        ensure_api_key(LLM_CONFIG)
        print("Configuration LLM trouvée. Chargement du modèle Gemini...")
        return GeminiLLM(LLM_CONFIG)
    except ValueError as e:
        print(f"Erreur de configuration : {e}", file=sys.stderr)
        sys.exit(1)


# --- Fonction principale du script ---

def main_precompute_deepdive():
    INPUT_FILE = DATASET_CONFIG.get("reviews_csv_path")
    INPUT_SEP = DATASET_CONFIG.get("reviews_csv_sep", ";")
    INPUT_HEADER = DATASET_CONFIG.get("reviews_csv_header", 1)

    OUTPUT_FILE = "data/clean/deep_dive_results.jsonl"

    if not INPUT_FILE:
        print("Erreur : 'reviews_csv_path' n'est pas défini dans DATASET_CONFIG (config.py).", file=sys.stderr)
        sys.exit(1)

    # 1. Charger le LLM
    llm = load_llm()
    print("LLM chargé.")

    # 2. Charger les données
    try:
        df = pd.read_csv(INPUT_FILE, sep=INPUT_SEP, header=INPUT_HEADER, names=["Review"])
        print(f"Fichier d'entrée '{INPUT_FILE}' chargé. ({len(df)} avis à analyser)")
    except FileNotFoundError:
        print(f"Erreur : Fichier '{INPUT_File}' non trouvé.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Erreur lors du chargement du CSV : {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Boucle d'analyse
    print(f"Démarrage de l'analyse Baseline + MetaMind. Sortie vers {OUTPUT_FILE}")

    with open(OUTPUT_FILE, 'w') as f_out:
        for row in tqdm(df.itertuples(), total=len(df), desc="Analyse (Deep Dive)"):
            review_text = row.Review
            context: List[Dict[str, str]] = []

            try:
                # --- Lancer les DEUX analyses ---

                # Analyse Baseline
                baseline_result = baseline_sentiment_json(llm, review_text, context, max_retries=1)

                # Analyse MetaMind (version 3 arguments)
                metamind_result = metamind_sentiment_json(llm, review_text, context)

                output_data = {
                    "review_text": review_text,
                    "baseline_result": baseline_result,
                    "metamind_result": metamind_result
                }

                f_out.write(json.dumps(output_data) + '\n')
                time.sleep(2)  # Politesse

            except Exception as e:
                print(f"\nErreur sur l'avis #{row.Index}: {e}")
                error_data = {
                    "review_text": review_text,
                    "baseline_result": {"error": str(e)},
                    "metamind_result": {"error": str(e)}
                }
                f_out.write(json.dumps(error_data) + '\n')
                time.sleep(2)

    print("\nAnalyse 'Deep Dive' terminée !")
    print(f"Fichier de résultats sauvegardé ici : '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main_precompute_deepdive()