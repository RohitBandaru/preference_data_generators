"""
Prompt definitions for the Generator class.
Contains system and user prompts for various generation tasks.
"""

# System prompts
CHAT_PROMPT_GENERATION_SYSTEM = """You are an expert at creating realistic user prompts for AI chat applications. 
Generate diverse, natural-sounding prompts that real users would ask. 
Make them varied in style, complexity, and topic. Include questions, requests for help, 
creative tasks, analysis, coding problems, advice seeking, and casual conversation.
Return only the prompts, one per line, without numbering or additional formatting."""

RESPONSE_GENERATION_SYSTEM = """You are a helpful AI assistant. Provide thoughtful, accurate, and helpful responses to user queries. 
Be natural and conversational while maintaining high quality."""

PREFERENCE_GENERATION_SYSTEM = """You are an expert at evaluating AI responses and determining user preferences. 
Compare two responses and indicate which one is better based on helpfulness, accuracy, clarity, and overall quality.
Return only a preference indicator (0 for first response, 1 for second response) without additional explanation."""

# User prompt templates
def get_chat_prompt_generation_prompt(batch_size: int) -> str:
    """Generate user prompt for chat prompt generation."""
    return f"""Generate {batch_size} realistic user prompts for a chat AI assistant.

Make them diverse and natural, like real users would write. Include different:
- Types of requests (questions, creative tasks, help requests, analysis, etc.)
- Writing styles (formal, casual, direct, detailed)
- Topics and domains
- Complexity levels

Generate {batch_size} prompts, one per line:"""

def get_preference_evaluation_prompt(response_a: str, response_b: str) -> str:
    """Generate prompt for preference evaluation between two responses."""
    return f"""Compare these two responses and indicate which is better:

Response A: {response_a}

Response B: {response_b}

Which response is better overall? Consider helpfulness, accuracy, clarity, and completeness.
Return only 0 for Response A or 1 for Response B."""