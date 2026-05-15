import os
from langchain_community.llms import Ollama
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from typing import Any, Iterator, List, Optional

class OllamaChatModel(BaseChatModel):
    model_name: str
    base_url: str
    temperature: float = 0.0
    _ollama: Any = None

    def __init__(self, model: str = None, base_url: str = None, temperature: float = 0.0, **kwargs):
        # Read from environment if not provided
        model_name = model or os.getenv("OLLAMA_MODEL")
        base_url = base_url or os.getenv("OLLAMA_BASE_URL")

        # Validate required parameters
        if not model_name:
            raise ValueError("OLLAMA_MODEL must be provided or set in environment")
        if not base_url:
            raise ValueError("OLLAMA_BASE_URL must be provided or set in environment")

        super().__init__(model_name=model_name, base_url=base_url, temperature=temperature, **kwargs)
        self._ollama = Ollama(model=self.model_name, base_url=self.base_url, temperature=self.temperature)
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs
    ) -> ChatResult:
        # Convert messages to text
        prompt = self._convert_messages_to_text(messages)
        
        # Generate response
        response = self._ollama.invoke(prompt, stop=stop, **kwargs)
        
        # Create chat generation
        generation = ChatGeneration(message=HumanMessage(content=response))
        
        return ChatResult(generations=[generation])
    
    def _convert_messages_to_text(self, messages: List[BaseMessage]) -> str:
        """Convert LangChain messages to text prompt"""
        prompt = ""
        for message in messages:
            if isinstance(message, SystemMessage):
                prompt += f"System: {message.content}\n\n"
            elif isinstance(message, HumanMessage):
                prompt += f"User: {message.content}\n\n"
            else:
                prompt += f"Assistant: {message.content}\n\n"
        
        prompt += "Assistant: "
        return prompt
    
    @property
    def _llm_type(self) -> str:
        return "ollama"