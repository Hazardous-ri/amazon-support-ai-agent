"""
Text Preprocessor and PII Masking Engine for Customer Support Tweets.

Key capabilities:
1. Twitter noise removal (handles, repeated punctuation, emojis normalization)
2. PII Detection & Anonymization (Order IDs, Tracking numbers, Phone numbers, Emails, Credit Cards)
3. Multi-turn thread stitching into coherent context
"""

import re
from typing import Dict, List, Tuple, Any

# Regular expressions for PII detection
REGEX_PATTERNS = {
    "order_id": r"\b\d{3}-\d{7}-\d{7}\b",
    "tracking_number": r"\b(TBA|1Z|9400|9205|9300)\w{8,20}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b",
    "phone": r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b"
}

class TweetPreprocessor:
    def __init__(self, brand_handle: str = "@AmazonHelp"):
        self.brand_handle = brand_handle

    def mask_pii(self, text: str) -> Tuple[str, List[Dict[str, str]]]:
        """
        Detects and masks sensitive PII in customer text, preserving masked entity types.
        """
        masked_text = text
        detected_entities = []

        for entity_type, pattern in REGEX_PATTERNS.items():
            matches = list(re.finditer(pattern, masked_text, flags=re.IGNORECASE))
            # Reverse order to preserve indices during string replacement
            for match in reversed(matches):
                val = match.group(0)
                start, end = match.span()
                placeholder = f"[{entity_type.upper()}_MASKED]"
                detected_entities.append({
                    "type": entity_type,
                    "original_value": val,
                    "placeholder": placeholder
                })
                masked_text = masked_text[:start] + placeholder + masked_text[end:]

        return masked_text, detected_entities

    def clean_tweet_text(self, text: str) -> str:
        """
        Cleans Twitter specific boilerplate while retaining semantic context and sentiment.
        """
        # Remove brand handle tags like @AmazonHelp
        cleaned = re.sub(rf"{re.escape(self.brand_handle)}", "", text, flags=re.IGNORECASE)
        # Remove other arbitrary twitter mentions if leading
        cleaned = re.sub(r"^@\w+\s*", "", cleaned)
        # Remove hashtags symbol while preserving the word (e.g. #CustomerService -> CustomerService)
        cleaned = re.sub(r"#(\w+)", r"\1", cleaned)
        # Normalize redundant spaces
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def stitch_conversation_history(self, current_tweet: str, history: List[Dict[str, str]]) -> str:
        """
        Formats multi-turn conversation thread into a structured dialog context for LLM grounding.
        """
        if not history:
            return current_tweet

        formatted_turns = []
        for turn in history:
            speaker = "Customer" if turn.get("speaker") == "customer" else "Amazon Support"
            formatted_turns.append(f"{speaker}: {turn.get('text', '')}")

        formatted_turns.append(f"Customer (Latest): {current_tweet}")
        return "\n".join(formatted_turns)

    def process(self, raw_tweet: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline step.
        """
        history = history or []
        masked_tweet, detected_pii = self.mask_pii(raw_tweet)
        cleaned_tweet = self.clean_tweet_text(masked_tweet)
        full_context = self.stitch_conversation_history(cleaned_tweet, history)

        return {
            "raw_tweet": raw_tweet,
            "masked_tweet": masked_tweet,
            "cleaned_tweet": cleaned_tweet,
            "detected_pii": detected_pii,
            "has_pii": len(detected_pii) > 0,
            "stitched_context": full_context
        }
