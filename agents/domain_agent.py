from typing import Dict, List, Any, Tuple
import math
import json
from .base_agent import BaseAgent
from prompts.prompt_templates import DOMAIN_AGENT_PROMPTS
from utils.helpers import parse_json_from_string


class DomainAgent(BaseAgent):
    """
    Domain Agent: Scores hypotheses in batch using JSON.
    """

    def __init__(self, config: Dict[str, Any], llm_interface: Any, social_memory_interface: Any):
        super().__init__(config, llm_interface)
        self.social_memory = social_memory_interface
        self.lambda_weight = config.get("lambda_weight", 0.6)
        self.domain_prompts = DOMAIN_AGENT_PROMPTS
        self.epsilon = config.get("epsilon", 1e-9)

    def process(self, hypotheses: List[Dict[str, Any]], user_input: str,
                conversation_context: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Scores hypotheses using P_cond and P_prior in batch.

        Returns:
            La LISTE des hypothèses, notées (avec 'score').
        """
        if not hypotheses:
            return []

        # Placeholder pour le raffinement (non utilisé pour garder la vitesse)
        refined_hypotheses = hypotheses

        scored_hypotheses = self._score_hypotheses(refined_hypotheses, user_input, conversation_context)

        return scored_hypotheses

    def _score_hypotheses(self, refined_hypotheses: List[Dict[str, Any]], user_input: str,
                          conversation_context: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Scores hypotheses using P_cond and P_prior in batch (Robust).
        """
        formatted_context = self._format_conversation_context(conversation_context)
        social_memory_summary = str(self.social_memory.get_summary(user_id="default_user"))

        # 1. Obtenir les probabilités en 2 appels batch
        p_cond_map = self.get_batch_conditional_probabilities(
            refined_hypotheses, user_input, formatted_context, social_memory_summary
        )
        p_prior_map = self.get_batch_prior_probabilities(refined_hypotheses)

        # 2. Boucle de calcul des scores (ROBUSTE)
        for h_tilde_i in refined_hypotheses:
            hyp_id = str(h_tilde_i.get("id"))

            # Correction Anti-Crash: utilise 0.5 si le parsing a échoué
            p_cond = p_cond_map.get(hyp_id, 0.5)
            p_prior = p_prior_map.get(hyp_id, 0.5)

            ig_i = math.log(p_cond + self.epsilon) - math.log(p_prior + self.epsilon)
            score_i = (self.lambda_weight * p_cond) + ((1 - self.lambda_weight) * ig_i)

            h_tilde_i['score'] = score_i
            h_tilde_i['p_cond'] = p_cond
            h_tilde_i['p_prior'] = p_prior
            h_tilde_i['ig'] = ig_i

        return refined_hypotheses

    def get_batch_conditional_probabilities(self, hypotheses: List[Dict[str, Any]], user_input: str,
                                            formatted_context: str, social_memory_summary: str) -> Dict[str, float]:
        """
        Estimate P(~h_i | u_t, C_t, M_t) pour un batch.
        """
        hypotheses_json = json.dumps(
            [{"id": h.get("id"), "explanation": h.get("explanation"), "type": h.get("type")} for h in hypotheses],
            indent=2)
        prompt_info = self.domain_prompts["conditional_probability"]
        prompt_template = prompt_info["prompt"]
        schema = prompt_info["schema"]

        prompt = self._format_prompt(
            template=prompt_template,
            u_t=user_input,
            C_t=formatted_context,
            M_t=social_memory_summary,
            hypotheses_json=hypotheses_json
        )
        response_text = self.llm.generate(prompt, response_schema=schema, temperature=0.2, max_tokens=8192)

        parsed_data = parse_json_from_string(response_text)
        prob_list = []

        if isinstance(parsed_data, dict):
            prob_list = parsed_data.get("probabilities", [])
        elif isinstance(parsed_data, list):
            prob_list = parsed_data  # Accepte une liste directe

        if not prob_list:
            print(f"[DomainAgent] Error parsing P_cond batch response: {response_text}")
            return {}

        prob_map = {}
        for item in prob_list:
            item_id = item.get("id")
            prob = item.get("probability")
            if item_id and prob is not None:
                prob_map[str(item_id)] = float(prob)
        return prob_map

    def get_batch_prior_probabilities(self, hypotheses: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Estimate P(~h_i) pour un batch.
        """
        hypotheses_json = json.dumps(
            [{"id": h.get("id"), "explanation": h.get("explanation"), "type": h.get("type")} for h in hypotheses],
            indent=2)
        prompt_info = self.domain_prompts["prior_probability"]
        prompt_template = prompt_info["prompt"]
        schema = prompt_info["schema"]

        prompt = self._format_prompt(
            template=prompt_template,
            hypotheses_json=hypotheses_json
        )
        response_text = self.llm.generate(prompt, response_schema=schema, temperature=0.2, max_tokens=8192)

        parsed_data = parse_json_from_string(response_text)
        prob_list = []

        if isinstance(parsed_data, dict):
            prob_list = parsed_data.get("probabilities", [])
        elif isinstance(parsed_data, list):
            prob_list = parsed_data

        if not prob_list:
            print(f"[DomainAgent] Error parsing P_prior batch response: {response_text}")
            return {}

        prob_map = {}
        for item in prob_list:
            item_id = item.get("id")
            prob = item.get("probability")
            if item_id and prob is not None:
                prob_map[str(item_id)] = float(prob)
        return prob_map