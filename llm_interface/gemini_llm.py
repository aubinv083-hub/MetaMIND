import os
import json
from google.generativeai import GenerativeModel
from google.generativeai.types import GenerationConfig
from google.api_core import exceptions
from typing import Dict, Any, Optional
from .base_llm import BaseLLM


class GeminiLLM(BaseLLM):
    """
    LLM interface implementation for Google Gemini models.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        api_key = self.config.get("api_key") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Gemini API key not found. Please set the GEMINI_API_KEY environment variable."
            )

        # NOTE: google.generativeai.configure(api_key=api_key) est souvent nécessaire
        # mais est géré par le SDK s'il trouve la variable d'env.

        self.model = GenerativeModel(model_name=self.config.get("model_name", "gemini-1.5-flash"))
        self.default_max_tokens = self.config.get("max_tokens", 8192)
        self.default_temperature = self.config.get("temperature", 0.7)

    def generate(self, prompt: str, response_schema: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """
        Generates text using the configured Gemini model.
        """
        max_output_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        temperature = kwargs.get("temperature", self.default_temperature)

        generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }

        # Activer le mode JSON si un schéma est fourni
        if response_schema:
            generation_config["response_mime_type"] = "application/json"
            # Note: Le SDK moderne de Gemini utilise response_schema dans generation_config
            # generation_config["response_schema"] = response_schema

        try:
            response = self.model.generate_content(
                contents=prompt,
                generation_config=generation_config
            )

            # 1. Vérifier blocage du prompt
            if response.prompt_feedback and response.prompt_feedback.block_reason:
                print(f"[GeminiLLM] Prompt blocked by API. Reason: {response.prompt_feedback.block_reason.name}")
                return f"Error: Prompt blocked by API. Reason: {response.prompt_feedback.block_reason.name}"

            # 2. Vérifier absence de candidats
            if not response.candidates:
                print(f"[GeminiLLM] Warning: API response was empty. Prompt: {prompt[:80].strip()}...")
                return "Error: The model did not return any candidates."

            # 3. Inspecter le premier candidat
            candidate = response.candidates[0]

            # 3a. Vérifier la raison de la fin AVANT de lire le texte
            finish_reason_value = getattr(candidate.finish_reason, 'value', 1)  # 1 = STOP

            if finish_reason_value != 1:  # 1 est la valeur pour "STOP"
                finish_reason_name = candidate.finish_reason.name if hasattr(candidate,
                                                                             'name') else f"Value({finish_reason_value})"
                print(f"[GeminiLLM] Response finished with non-OK reason: {finish_reason_name}")

                if finish_reason_value == 2:  # 2 = MAX_TOKENS
                    print(f"[GeminiLLM] Error: Response cut off by MAX_TOKENS. Increase max_tokens for this call.")
                    if candidate.content and candidate.content.parts:
                        print("[GeminiLLM] Warning: Returning partial content due to MAX_TOKENS.")
                        return candidate.content.parts[0].text.strip()
                    return "Error: Response cut off by MAX_TOKENS."

                if finish_reason_value == 3:  # 3 = SAFETY
                    print(f"[GeminiLLM] Details: Safety Ratings: {candidate.safety_ratings}")
                    return f"Error: Response blocked due to safety filters. Details: {candidate.safety_ratings}"

                return f"Error: Response stopped for reason: {finish_reason_name}"

            # 4. Si finish_reason == "STOP", on peut récupérer le texte
            if candidate.content and candidate.content.parts:
                return candidate.content.parts[0].text.strip()

            # 5. Fallback si `STOP` mais `parts` est vide
            try:
                if response.text:
                    return response.text.strip()
            except Exception:
                pass

            print(f"[GeminiLLM] Warning: Response OK (STOP) but no content parts. Prompt: {prompt[:80].strip()}...")
            return "Error: Model returned STOP but no content."

        except exceptions.InvalidArgument as e:
            print(f"[GeminiLLM] API Error (Invalid Argument): {e}")
            return f"Gemini API Error: {e}"
        except Exception as e:
            print(f"[GeminiLLM] Unexpected error during API call: {e}")
            return f"Unexpected error during Gemini response generation: {e}"