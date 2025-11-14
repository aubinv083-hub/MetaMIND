from typing import Dict, List, Any, Optional, Tuple
from .base_agent import BaseAgent
from prompts.prompt_templates import TOM_AGENT_PROMPTS
from utils.helpers import parse_json_from_string
import json

class ToMAgent(BaseAgent):
    """
    Theory-of-Mind (ToM) Agent: Generates mental state hypotheses in a batch.
    """

    def __init__(self, config: Dict[str, Any], llm_interface: Any, social_memory_interface: Any):
        super().__init__(config, llm_interface)
        self.social_memory = social_memory_interface
        self.hypothesis_count_k = config.get("hypothesis_count_k", 3) # 3 est plus rapide
        self.tom_prompts = TOM_AGENT_PROMPTS

    def process(self, user_input: str, conversation_context: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Generate a set of mental state hypotheses based on user input and context
        by calling the LLM ONCE for a batch generation.
        """
        formatted_context = self._format_conversation_context(conversation_context)
        social_memory_summary = str(self.social_memory.get_summary(user_id="default_user"))

        prompt_info = self.tom_prompts["mental_state_hypothesis_generation"]
        prompt_template = prompt_info["prompt"]
        schema = prompt_info["schema"]

        prompt = self._format_prompt(
            template=prompt_template,
            u_t=user_input,
            C_t=formatted_context,
            M_t=social_memory_summary,
            k=self.hypothesis_count_k
        )

        raw_response = self.llm.generate(
            prompt,
            response_schema=schema,
            temperature=0.5,
            max_tokens=4096 # Utilise la config par défaut
        )

        hypotheses = self._parse_batch_hypothesis_generation(raw_response)
        return hypotheses

    def _parse_batch_hypothesis_generation(self, llm_response: str) -> List[Dict[str, Any]]:
            """
            Parse the single JSON response containing a list of hypotheses.
            """
            try:
                parsed_data = parse_json_from_string(llm_response)

                if not parsed_data:
                    print(f"[ToMAgent] Error: JSON response was null or empty. Response: {llm_response}")
                    return []

                hypotheses_list = []
                if isinstance(parsed_data, list):
                    hypotheses_list = parsed_data
                elif "hypotheses" in parsed_data and isinstance(parsed_data["hypotheses"], list):
                    hypotheses_list = parsed_data["hypotheses"]
                elif "mental_state_hypotheses" in parsed_data and isinstance(parsed_data["mental_state_hypotheses"], list):
                    hypotheses_list = parsed_data["mental_state_hypotheses"]
                else:
                    print(f"[ToMAgent] Error: JSON missing 'hypotheses' list. Response: {llm_response}")
                    return []

                formatted_hypotheses = []
                for i, h in enumerate(hypotheses_list):
                    desc = h.get("description", h.get("hypothesis_text", h.get("hypothesis")))
                    h_type = h.get("type", h.get("hypothesis_type"))

                    if not desc or not h_type:
                        print(f"[ToMAgent] Warning: Skipping malformed hypothesis: {h}")
                        continue

                    formatted_hypotheses.append({
                        "id": f"hyp_{i + 1}",
                        "explanation": desc,
                        "type": h_type,
                        # C'est ici que le placeholder "N/A" a été ajouté
                        "evidential_basis": {"linguistic_signals": "N/A", "contextual_drivers": "N/A", "memory_anchors": "N/A"}
                    })
                return formatted_hypotheses

            except Exception as e:
                print(f"[ToMAgent] Unexpected error parsing hypotheses: {e}\nResponse: {llm_response}")
                return []