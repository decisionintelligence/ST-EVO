import os
from typing import List, Union, Optional, Tuple

import aiohttp
from dotenv import load_dotenv
from tenacity import retry, wait_random_exponential, stop_after_attempt

from STEVO.llm.format import Message
from STEVO.llm.llm import LLM
from STEVO.llm.llm_registry import LLMRegistry

load_dotenv()
MINE_BASE_URL = os.getenv('BASE_URL')
MINE_API_KEYS = os.getenv('API_KEY')


# The original openai paradigm post
# @retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
# async def achat(
#     model: str,
#     msg: List[Dict],):
#     request_url = MINE_BASE_URL
#     authorization_key = MINE_API_KEYS
#     headers = {
#         'Content-Type': 'application/json',
#         'authorization': authorization_key
#     }
#     data = {
#         "name": model,
#         "inputs": {
#             "stream": False,
#             "msg": repr(msg),
#         }
#     }
#     async with aiohttp.ClientSession() as session:
#         async with session.post(request_url, headers=headers ,json=data) as response:
#             response_data = await response.json()
#             prompt = "".join([item['content'] for item in msg])
#             cost_count(prompt,response_data['data'],model)
#             return response_data['data']

# The current self-deployed paradigm
@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(
        model: str,
        msg: List[Message],
        *,
        temperature: float,
):
    headers = {
        'Content-Type': 'application/json',
        'Authorization': MINE_API_KEYS
    }

    data = {
        "model": model,
        "temperature": temperature,
        "stream": False,
        "messages": msg,
        "logprobs": True,
        "top_logprobs": 20
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(MINE_BASE_URL, headers=headers, json=data) as response:
            if response.status != 200:
                raise Exception(f"vLLM请求失败: {response.status} - {await response.text()}")

            response_data = await response.json()

            completion_content = response_data["choices"][0]["message"]["content"]
            logprobs = response_data["choices"][0]["logprobs"]["content"]

            return completion_content, logprobs, response_data["usage"]


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Tuple[list[str], list[dict], dict]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat(self.model_name, messages, temperature=temperature)

    def gen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass
