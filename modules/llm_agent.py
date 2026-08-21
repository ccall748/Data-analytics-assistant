"""
LLM Agent 模块 - 多 Provider 支持

支持 Anthropic Claude 和 OpenAI GPT 两种后端，
通过统一的接口进行对话，支持流式输出。
"""
import re
from abc import ABC, abstractmethod
from typing import Generator, Optional

import streamlit as st

from config import (
    MODEL_PROVIDER,
    ANTHROPIC_API_KEY,
    OPENAI_API_KEY,
    ANTHROPIC_MODEL,
    OPENAI_MODEL,
    OPENAI_BASE_URL,
)


class LLMProvider(ABC):
    """LLM Provider 抽象基类"""

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
    ) -> Generator[str, None, None]:
        """
        发送对话请求，生成器返回 token 片段。

        Args:
            messages: 消息列表 [{"role": "system"|"user"|"assistant", "content": "..."}]
            stream: 是否流式返回

        Yields:
            str: token 片段（非流式则一次返回全部）
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """检查此 Provider 是否可用（API Key 已配置）"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API 适配器"""

    def __init__(self):
        self._client = None

    @property
    def name(self) -> str:
        return "Anthropic Claude"

    def is_available(self) -> bool:
        return bool(ANTHROPIC_API_KEY and ANTHROPIC_API_KEY != "sk-ant-xxxxxxxxxxxxxxxxxxxxxxxx")

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        return self._client

    def chat(self, messages: list[dict], stream: bool = True) -> Generator[str, None, None]:
        client = self._get_client()

        # 分离 system 消息和普通消息
        system_msg = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg += msg["content"] + "\n"
            else:
                chat_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

        if stream:
            with client.messages.stream(
                model=ANTHROPIC_MODEL,
                max_tokens=4096,
                system=system_msg.strip(),
                messages=chat_messages,
            ) as stream_obj:
                for text in stream_obj.text_stream:
                    yield text
        else:
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=4096,
                system=system_msg.strip(),
                messages=chat_messages,
            )
            yield response.content[0].text


class OpenAIProvider(LLMProvider):
    """OpenAI API 适配器"""

    def __init__(self):
        self._client = None

    @property
    def name(self) -> str:
        return "OpenAI"

    def is_available(self) -> bool:
        return bool(OPENAI_API_KEY and OPENAI_API_KEY != "sk-xxxxxxxxxxxxxxxxxxxxxxxx")

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            kwargs = {"api_key": OPENAI_API_KEY}
            if OPENAI_BASE_URL:
                kwargs["base_url"] = OPENAI_BASE_URL
            self._client = OpenAI(**kwargs)
        return self._client

    def chat(self, messages: list[dict], stream: bool = True) -> Generator[str, None, None]:
        client = self._get_client()

        if stream:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=4096,
                stream=True,
            )
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        else:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=4096,
            )
            yield response.choices[0].message.content


def get_llm_provider() -> Optional[LLMProvider]:
    """
    根据配置获取 LLM Provider 实例。

    Returns:
        LLMProvider 实例，如果没有可用的 Provider 则返回 None
    """
    if MODEL_PROVIDER == "openai":
        provider = OpenAIProvider()
        if provider.is_available():
            return provider
        # fallback 到 anthropic
        fallback = AnthropicProvider()
        if fallback.is_available():
            st.warning("OpenAI API Key 未配置，已切换到 Anthropic Claude。")
            return fallback

    # 默认 anthropic
    provider = AnthropicProvider()
    if provider.is_available():
        return provider

    # 尝试 openai 作为 fallback
    fallback = OpenAIProvider()
    if fallback.is_available():
        st.warning("Anthropic API Key 未配置，已切换到 OpenAI。")
        return fallback

    return None


def extract_code_from_response(text: str) -> list[str]:
    """
    从 LLM 回复中提取 Python 代码块。

    支持三种格式：
    1. ```python\n...\n```
    2. ```\n...\n```（无语言标记）
    3. 无标记的代码（通过 import 语句判断）

    Args:
        text: LLM 的原始回复文本

    Returns:
        提取出的 Python 代码列表
    """
    codes = []

    # 模式1：```python ... ```
    pattern1 = r"```python\s*\n(.*?)```"
    matches = re.findall(pattern1, text, re.DOTALL)
    codes.extend(m.strip() for m in matches)

    # 模式2：``` ... ```（无语言标记但包含明显的 Python 代码特征）
    if not codes:
        pattern2 = r"```\s*\n(.*?)```"
        matches2 = re.findall(pattern2, text, re.DOTALL)
        for m in matches2:
            m = m.strip()
            # 判断是否像 Python 代码
            if any(kw in m for kw in ["import ", "df[", "df.", "dfs[", "df_",
                                        "print(", "pd.", "px.", "plt.", "np."]):
                codes.append(m)

    return codes


def build_conversation_messages(
    system_prompt: str,
    chat_history: list[dict],
    user_question: str,
) -> list[dict]:
    """
    构建发送给 LLM 的消息列表。

    Args:
        system_prompt: 系统提示词
        chat_history: 历史对话 [{"role": "user/assistant", "content": "..."}]
        user_question: 当前用户问题

    Returns:
        完整的消息列表
    """
    messages = [{"role": "system", "content": system_prompt}]

    # 限制历史轮数（保留最近 6 轮 = 12 条消息）
    recent_history = chat_history[-12:] if len(chat_history) > 12 else chat_history
    messages.extend(recent_history)

    messages.append({"role": "user", "content": user_question})
    return messages
