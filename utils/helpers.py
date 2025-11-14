import json
import re
from typing import Any


def parse_json_from_string(text: str) -> Any:
    """
    Tries to extract a JSON object or list from a string that might
    contain extra text (like "Here is the JSON: ... ```json ... ```").
    """
    if not text or not isinstance(text, str):
        return None

    # 1. Essayer une analyse directe
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass  # Continuer pour essayer d'extraire

    # 2. Essayer d'extraire d'un bloc de code markdown
    # (Ex: ```json ... ```)
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text, re.IGNORECASE)
    if match:
        json_str = match.group(1).strip()
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse extracted JSON markdown. Error: {e}. String: {json_str[:200]}...")
            return None  # L'extraction a échoué

    # 3. Essayer de trouver le premier '{' ou '['
    # (Ex: "Here is the result: {"key": "value"}")
    first_brace = text.find('{')
    first_bracket = text.find('[')

    start_index = -1

    if first_brace == -1 and first_bracket == -1:
        return None  # Aucun JSON trouvé

    if first_brace != -1 and first_bracket != -1:
        start_index = min(first_brace, first_bracket)
    elif first_brace != -1:
        start_index = first_brace
    else:
        start_index = first_bracket

    json_str = text[start_index:]

    # 4. Essayer de parser la sous-chaîne
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass  # Échec

    # 5. Échec final
    print(f"Error: Failed to parse JSON from string. String: {text[:200]}...")
    return None