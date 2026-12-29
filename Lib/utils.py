import os
import json
from typing import Any, Dict, List, Optional
import re


def result_revise(result):
    if result.startswith("```"):
        result = result.strip("```").strip()
    if result.startswith("json"):
        result = result.replace("json", "").strip()
    if result.startswith("Result:") or result.startswith("JSON:"):
        result = result.replace("Result:", "").replace("JSON:", "").strip()
    if result.startswith("The final answer is:"):
        result = result.replace("The final answer is:", "").strip()
    if "True" in result:
        result = result.replace("True", "true")
    if "False" in result:
        result = result.replace("False", "false")
    if "None" in result:
        result = result.replace("None", "null")
    if "is_hallucinated" in result:
        result = result.replace("is_hallucinated", "is_hallucination")
    if "is_hallucinator" in result:
        result = result.replace("is_hallucinator", "is_hallucination")
    if "hallusion_reason" in result:
        result = result.replace("hallusion_reason", "hallucination_reason")
    if "hallulation_reason" in result:
        result = result.replace("hallulation_reason", "hallucination_reason")
    if "halluckination_reason" in result:
        result = result.replace("halluckination_reason", "hallucination_reason")
    if "halluction_reason" in result:
        result = result.replace("halluction_reason", "hallucination_reason")
    if "hallucination_step" in result:
    # 修正 hallucination_step 字段为纯数字
        result = re.sub(r'("hallucination_step"\s*:\s*)Step\s*(\d+)', r'\1\2', result)
    if result.endswith(",\n}"):
        result = result.replace(",\n}", "\n}")

    if result.startswith("{") == False or result.endswith("}") == False:
        # json_match = re.search(r'(\{.*\})', result, re.DOTALL)
        json_match = re.search(r'\{\s*"is_hallucination".*?\}', result, re.DOTALL)
        if json_match:
            result = json_match.group(0)

    return result


def is_json_string(s: str) -> bool: 
    """检查字符串是否为有效的 JSON 格式"""
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False

def loads_json_lenient(s: str):
    """若存在非法反斜杠转义，先修复再 json.loads。"""
    # 检测是否有非法反斜杠转义（如 \l 或 \u 后不足4位）

    import json, re

    is_json = is_json_string(s)
    if is_json:
        return s
    
    if re.search(r'(?<!\\)\\_(?!_)', s):
        s = re.sub(r'(?<!\\)\\_(?!_)', r'\\\\_', s)
    
    is_json = is_json_string(s)
    if is_json:
        return s

    if re.search(r'(\\(?!["\\/bfnrtu]))|(\\u(?![0-9a-fA-F]{4}))', s):
        # \X（X 非 " \/ b f n r t u）→ \\X
        s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
        # \u 后不足4位 hex → 把反斜杠转义掉，避免无效 \uXXXX
        s = re.sub(r'\\u(?![0-9a-fA-F]{4})', r'\\\\u', s)
    if_json = is_json_string(s)
    if if_json:
        return s
    
    s = re.sub(r'\\{3,}', r'\\\\', s)
    if_json = is_json_string(s)
    if if_json:
        return s
    return s

def _json_obj(o: Any) -> str:
    """紧凑 JSON（对象/字典用在 arguments 部分）"""
    return json.dumps(o, ensure_ascii=False, separators=(",", ": "))


def as_braced_string(s: str) -> str:

    # 如果字符串已经包含转义的双引号（\"），则不再重复转义
    if '\"' in s:
        return '{"' + s + '"}'
    return '{"' + s.replace('"', '\"') + '"}'

def get_response_chunck(response: List[Any]) -> List[str]:

    tool_responses_str_list = []

    for reponse_step in response:
        if isinstance(reponse_step, str):
            tool_responses_str_list.append(reponse_step)
        elif isinstance(reponse_step, dict):
            tool_responses_str_list.append(json.dumps(reponse_step, ensure_ascii=False))
        elif isinstance(reponse_step, list):
            result = []
            for item in reponse_step:
                if isinstance(item, dict):
                    result.append(str(item))
                else:
                    result.append(str(item))
            response_str = ", ".join(result)
            tool_responses_str_list.append(response_str)

    return tool_responses_str_list


def get_tool_call_chunks(tool_calls: List[Dict[str, Any]]) -> List[str]:
    call_chunks = []
    for call in tool_calls or []:
        name = call.get("name")
        args = call.get("arguments", {})
        call_chunks.append(
            f'{{Calling tool: "{name}" with arguments: {_json_obj(args)}}}'
        )
    return call_chunks

def format_step_block(step_count: str,
                      content_str: str,
                      tool_calls: List[Dict[str, Any]],
                      tool_responses: List[Any]) -> str:
    # Content 行
    line_content = f'Content at step {step_count}: {{{content_str}}}'
 
    # Tool Calls 行
    call_chunks = get_tool_call_chunks(tool_calls)
    line_calls = f'Tool Calls at step {step_count}: {call_chunks}'

    # Tool Responses 行
    resp_chunks = get_response_chunck(tool_responses)
    line_resps = f'Tool Responses at step {step_count}: {resp_chunks}'

    return "; ".join([line_content, line_calls, line_resps])

def _get_sorted_json_files(directory_path):
    """Gets and sorts JSON files numerically from a directory."""
    try:
        files = [f for f in os.listdir(directory_path) if f.endswith('.json')]
        return sorted(files, key=lambda x: int(''.join(filter(str.isdigit, x)) or 0))
    except FileNotFoundError:
        print(f"Error: Directory not found at {directory_path}")
        return []
    except Exception as e:
        print(f"Error reading or sorting files in {directory_path}: {e}")
        return []

def _load_json_data(file_path):
    """Loads data from a JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {file_path}")
        return None
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def get_sample_points(data_path: str, num_points: int) -> List[int]:


    data = _load_json_data(data_path)

    information_gain_scores = data.get("information_gain_scores", [])
    relevance_scores = data.get("relevance_scores", [])

    score_list = []
    alpha = 0.8
    for index in range(len(information_gain_scores)):
        step_num = index + 1
        info_gain_normal = (information_gain_scores[index] - min(information_gain_scores)) / (max(information_gain_scores) - min(information_gain_scores))
        relevance_score_normal = (relevance_scores[index] - min(relevance_scores)) / (max(relevance_scores) - min(relevance_scores))

        score = alpha * (relevance_score_normal) + (1 - alpha) * (1 - info_gain_normal)
        score_data = (step_num, score)
        score_list.append(score_data)

    score_list.sort(key=lambda x: x[1], reverse=True)

    top_steps = [step for step, _ in score_list[:num_points]]

    return top_steps



def find_next_point(check_points, current_point):
    # Find the next most important point after the current point with a larger index

    idx = check_points.index(current_point)

    for j in range(idx + 1, len(check_points)):
        if check_points[j] > current_point:
            return check_points[j]
    return None  # Return None if no such point exists

def find_previous_point(check_points, current_point):
    # Find the next most important point before the current point with a smaller index

    idx = check_points.index(current_point)

    for j in range(idx + 1, len(check_points)):
        if check_points[j] < current_point:
            return check_points[j]
    return None  # Return None if no such point exists


