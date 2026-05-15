import os
# Removed Groq import - using Ollama with DeepSeek-R1 instead
from dotenv import load_dotenv
import json_repair
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAI
from typing import List, Optional

# Import RAG prompts from centralized location
import sys
sys.path.append('../../AutoRAG')
from evaluation.prompts import QUERY_EXPANSION_PROMPT


# Load environment variables from the consolidated .env file
load_dotenv('../../AutoRAG/.env')

# LLM Configuration
USE_OLLAMA = os.getenv("USE_OLLAMA", "true").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")

# Validate required environment variables
if USE_OLLAMA:
    if not OLLAMA_BASE_URL:
        raise ValueError("OLLAMA_BASE_URL must be set in environment when USE_OLLAMA=true")
    if not OLLAMA_MODEL:
        raise ValueError("OLLAMA_MODEL must be set in environment when USE_OLLAMA=true")

# Initialize LLM based on configuration
if USE_OLLAMA:
    try:
        from langchain_ollama import OllamaChatModel as LocalOllamaChatModel
        ChatGroq = LocalOllamaChatModel  # Alias for compatibility
    except ImportError:
        # Fallback: create OllamaChatModel locally
        from langchain_community.llms import Ollama
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
        from langchain_core.outputs import ChatResult, ChatGeneration
        
        class OllamaChatModel(BaseChatModel):
            model_name: str
            base_url: str
            _ollama: Any = None
            
            def __init__(self, model: str = None, base_url: str = None, **kwargs):
                # Read from environment if not provided
                model_name = model or os.getenv("OLLAMA_MODEL", "deepseek-r1")
                base_url = base_url or os.getenv("OLLAMA_BASE_URL")
                
                # Validate required parameters
                if not model_name:
                    raise ValueError("OLLAMA_MODEL must be provided or set in environment")
                if not base_url:
                    raise ValueError("OLLAMA_BASE_URL must be provided or set in environment")
                
                super().__init__(model_name=model_name, base_url=base_url, **kwargs)
                self._ollama = Ollama(model=self.model_name, base_url=self.base_url)
            
            def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs) -> ChatResult:
                prompt = self._convert_messages_to_text(messages)
                response = self._ollama.invoke(prompt, stop=stop, **kwargs)
                generation = ChatGeneration(message=HumanMessage(content=response))
                return ChatResult(generations=[generation])
            
            def _convert_messages_to_text(self, messages: List[BaseMessage]) -> str:
                prompt = ""
                for message in messages:
                    if hasattr(message, 'content'):
                        content = message.content
                    else:
                        content = str(message)
                    prompt += f"User: {content}\n\n"
                prompt += "Assistant: "
                return prompt
            
            @property
            def _llm_type(self) -> str:
                return "ollama"
        
        ChatGroq = OllamaChatModel  # Alias for compatibility
else:
    # Fallback to OpenAI instead of Groq
    from langchain_openai import ChatOpenAI as ChatGroq

llm_model = [
    OLLAMA_MODEL if USE_OLLAMA else "deepseek-r1",
    "gpt-4o"
]

llm = ChatGroq(
    model=llm_model[0],
    base_url=OLLAMA_BASE_URL if USE_OLLAMA else None,
    api_key=os.getenv("OPENAI_API_KEY") if not USE_OLLAMA else None,
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

def changeLLMModel(llm_model):
    global llm
    if(llm_model == OLLAMA_MODEL or llm_model == "deepseek-r1"):
        llm = ChatGroq(
            model=llm_model,
            base_url=OLLAMA_BASE_URL if USE_OLLAMA else None,
            api_key=os.getenv("OPENAI_API_KEY") if not USE_OLLAMA else None,
            temperature=0,
            max_retries=2,
        )
    else:
        llm = OpenAI(model_name="gpt-4o")

def query_error_handler(chain, parameters):
    # so naive but works in general, try 10 times every 10 seconds.
    for i in range(0, 2):
        try:
            results = chain.invoke(parameters)
            return results
        except Exception as e:
            print(e)
            print('Exception during query LLM, probably API limit.')
            time.sleep(15) # wait for API to replenish


def query_llm(formatted_prompt):
    persona = "Act as an en expert for bayesian network knowledge extraction. Your task is to extract meaningful variables for clinical decision and medical contexts based on given query."
    output_template = """
    \n\nFormat your output as a JSON. Do not put other parameters inside the variable. 
    output = [
        {{ "variable 1": "short description / reasoning" }},
        {{ "variable 2": "short description / reasoning" }}
    ]
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", persona),
        output_template,
        ("human", f"Given Query: {formatted_prompt}")
    ])    
    chain = prompt | llm
    parameters = {}
    result = query_error_handler(chain, parameters)

    json_content = json_repair.loads(result.content)

    return {"extracted_json": json_content}


def query_llm_for_state_elicitation(formatted_prompt):
    persona = "Act as an en expert for bayesian network knowledge extraction. Your task is to generate meaningful classification of state or condition from a given term to help construct precise bayesian network variable."
    output_template = """
    \n\nFormat your output as a JSON. Do not put other parameters inside the variable. 
    output = [
        {{ "state 1": "short description / reasoning" }},
        {{ "state 2": "short description / reasoning" }}
    ]

    example:
    input = Hoarseness
    output = [
        {{"Acute Hoarseness": "Sudden onset of hoarseness, potentially related to acute laryngeal inflammation or injury"}},
        {{"Chronic Hoarseness": "Persistent hoarseness lasting more than 2 weeks, potentially indicating underlying laryngeal pathology"}},
        {{"Severe Hoarseness": "Significant change in voice quality, pitch, or volume, making communication difficult or impossible" }},
        {{"Mild Hoarseness": "Slight change in voice quality, pitch, or volume, still able to communicate effectively"}}
    ]
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", persona),
        output_template,
        ("human", f"input: {formatted_prompt}")
    ])    
    chain = prompt | llm
    parameters = {}
    result = query_error_handler(chain, parameters)
    json_content = json_repair.loads(result.content)
    
    return {"extracted_json":json_content}

def query_llm_for_relationship_elicitation(formatted_prompt):
    persona = "As an expert in causal relationship you have to think step-by-step to investigate the possible relationships between parent (cause) variable and child (effect) variable in medical bayesian network. The basic structure of medical bayesian network describe evidence (diagnostic tools, signs, symptoms) as the end of node to indicate proof of particular condition."
    output_template = """
    Format your output as JSON like example below:
    output = [
        {{ "relationship type": "short reasoning / description" }}
    ]

    Example:
    Parent: Tumor Size
    Parent Description: Primary tumor size, ranging from T0 (no evidence) to T4 (large tumor with significant invasion)
    Child: Poor Nutrition
    Child Description: A diet lacking essential nutrients, such as fruits and vegetables, may increase the risk of laryngeal cancer.

    output = [
        {{ "direct cause-effect": "As tumor size increases, it can physically obstruct the throat or cause pain while swallowing, leading to difficulties in eating and, subsequently, poor nutrition."}},
        {{ "reverse causality": "Poor nutrition may contribute to the development and progression of laryngeal cancer, which, in turn, affects tumor size. However, this relationship flows from poor nutrition to tumor size, not the other way around."}},
        {{ "indirect association": "Tumor size might be indirectly linked to poor nutrition through factors such as treatment side effects (e.g., chemotherapy or radiation), which could suppress appetite or make it difficult to consume nutrients."}}
    ]

    Parent: HPV infection
    Parent Description: HPV-16, has been implicated in the development of laryngeal cancer, especially in younger patients.
    Child: Laryngeal Cancer.
    Child Description: Cancer that can develop in any part of the larynx.

    output = [
        {{ "direct cause-effect": "HPV infection, particularly HPV-16, can cause genetic mutations in the cells of the larynx, leading to the development of laryngeal cancer. This virus directly disrupts normal cellular functions, promoting cancerous growth." }},
        {{ "biological pathway": "HPV-16 introduces viral oncogenes (E6 and E7) into laryngeal cells, which interfere with tumor suppressor genes (p53 and Rb), increasing the likelihood of malignant transformation of these cells and the onset of laryngeal cancer."}},
        {{ "risk factor": "HPV infection is a significant risk factor for the development of laryngeal cancer, especially in younger patients who may not have other traditional risk factors such as smoking or heavy alcohol use." }}
    ]

    
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", persona),
        output_template,
        ("human", f"input:\n {formatted_prompt}")
    ])
    chain = prompt | llm
    parameters = {}
    result = query_error_handler(chain, parameters)
    json_content = json_repair.loads(result.content)
    
    return {"extracted_json":json_content}


def query_llm_query_expansion(query):
    chain = QUERY_EXPANSION_PROMPT | llm
    parameters = {"given_question":query}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)