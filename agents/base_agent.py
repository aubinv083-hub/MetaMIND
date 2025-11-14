from typing import Dict, Any, List


class BaseAgent:
    """
    Base class for all agents in the Metamind system.
    """

    def __init__(self, config: Dict[str, Any], llm_interface: Any):
        """
        Initialize the Base Agent.

        Args:
            config: Configuration for the agent.
            llm_interface: Interface to the language model.
        """
        self.config = config
        self.llm = llm_interface

    def _format_prompt(self, template: str, **kwargs) -> str:
        """
        Format a prompt template with given keyword arguments.
        """
        return template.format(**kwargs)

    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the LLM's response string into a structured format.
        """
        return {"text": response}

    def _format_conversation_context(self, conversation_context: List[Dict[str, str]]) -> str:
        """
        Format the conversation context for inclusion in prompts.
        """
        if not conversation_context:
            return "No previous conversation history."

        formatted_history = []
        for turn in conversation_context:
            speaker = turn.get("speaker", "Unknown")
            utterance = turn.get("utterance", "")
            formatted_history.append(f"{speaker}: {utterance}")
        return "\n".join(formatted_history)

    def process(self, *args, **kwargs) -> Any:
        """
        Main processing method for the agent.
        """
        raise NotImplementedError("Each agent must implement its own process method.")