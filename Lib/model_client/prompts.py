#ALL_At_Once Prompt Templates

ALL_AT_ONCE_USER_PROMPT = """\
Given a question and an agent trajectory that contains all reasoning and action steps taken by the agent to answer the question. Your task is to determine whether the agent's final answer contains hallucinated content that contradicts the real-world facts or the question's ground truth. If hallucinated, you need to further identify the first step that introduced the hallucination, and explain the cause.

<Question>{problem}</Question>

<Agent Trajectory>{chat_content}</Agent Trajectory>

Based on the question and agent trajectory, please predict the following:
1. Examine the agent's answer in the given <Agent Trajectory> for the provided <Question>. If the answer contains hallucinated content, please set <is_hallucinated> to True, otherwise set <is_hallucinated> to False.
2. If <is_hallucinated> is True, identify the first step in the <Agent Trajectory> that introduces this hallucination and explain the cause. If <is_hallucinated> is False, set both hallucination_step and hallucination_reason to null.
"""  

ALL_AT_ONCE_FORMAT_PROMPT = """
ABSOLUTELY do not return your reasoning process. Return ONLY one JSON object that matches the format below and nothing else (in particular, never start your response with "JSON" or "Result"):
{
    "is_hallucination": True/False: { "type": "boolean" },
    "hallucination_step": Step Number { "type": ["integer", "null"], "minimum": 1 },
    "hallucination_reason": Reason for Hallucination { "type": ["string", "null"], "maxLength": 1000},
}
"""


# Step-by-Step Prompt Templates
STEP_BY_STEP_USER_PROMPT = """\
Given a question and an agent trajectory up to the current reasoning and action steps taken by the agent to answer the question. Your task is to determine whether this most recent agent's step contains hallucinated content that could induce the question-solving process to produce an incorrect answer, and if so, explain the cause.

<Question>{problem}</Question>

<Agent Trajectory>{chat_content}</Agent Trajectory>

Based on the question and agent trajectory, please predict the following:
1. Examine the agent's answer in the given <Agent Trajectory> for the provided <Question>. If the answer contains hallucinated content, please set <is_hallucinated> to True, otherwise set <is_hallucinated> to False.
2. If <is_hallucinated> is True, explain the reason that introduces or causes this hallucination. If <is_hallucinated> is False, set hallucination_reason to null.
"""  
STEP_BY_STEP_FORMAT_PROMPT = """
Return ONLY one JSON object that matches the format below and nothing else (in particular, never start your response with "JSON" or "Result"):
{
    "is_hallucination": True/False: { "type": "boolean" },
    "hallucination_reason": Reason for Hallucination { "type": ["string", "null"], "maxLength": 1000},
}
"""

