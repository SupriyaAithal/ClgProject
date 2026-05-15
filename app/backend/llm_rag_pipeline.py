import os

os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
# Disable proxy settings for requests and urllib3
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["HF_HUB_DISABLE_PROXY"] = "1"



import json
import json_repair
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
import chromadb
# from chromadb.db.base import UniqueConstraintError
from chromadb.utils import embedding_functions
import torch, gc
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoModel
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import requests
from bs4 import BeautifulSoup
import time
import re
from sentence_transformers import SentenceTransformer
from langchain_openai import OpenAI

# Import RAG prompts from centralized location
import sys
sys.path.append('../../AutoRAG')
from evaluation.prompts import QUERY_EXPANSION_PROMPT, HYDE_EXPANSION_PROMPT

# Import BN prompts from app/backend
from prompts import (
    FORMATTING_FOR_EXTRACTION,
    FORMATTING_FOR_RELATIONSHIP,
    IS_ANSWER_SUFFICIENT_PROMPT,
    CONVERT_QUESTION_TO_ADVANCED_PUBMED_SEARCH,
    FORMAT_ANSWER_WITH_DESCRIPTION_PROMPT
)


# Load environment variables from the consolidated .env file
# Try multiple paths to find the .env file
env_paths = [
    '../../AutoRAG/.env',
    '../AutoRAG/.env',
    './AutoRAG/.env',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../AutoRAG/.env')
]

env_loaded = False
for env_path in env_paths:
    if os.path.exists(env_path):
        load_dotenv(env_path)
        env_loaded = True
        print(f"Loaded environment from: {env_path}")
        break

if not env_loaded:
    print("Warning: Could not find .env file, using default environment variables")

# LLM Configuration
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"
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


CHROMA_DB_PATH = os.path.abspath(os.path.join(os.getcwd(), '..', 'chroma'))  # Moves one level up


# Initialize ChromaDB client
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

embedding_model_name = [
    "Alibaba-NLP/gte-large-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "neuml/pubmedbert-base-embeddings"
]

reranker_models = [
    "Alibaba-NLP/gte-multilingual-reranker-base",
    "BAAI/bge-reranker-large",
]

llm = ChatGroq(
    model=OLLAMA_MODEL if USE_OLLAMA else "gpt-4o-mini",
    base_url=OLLAMA_BASE_URL if USE_OLLAMA else None,
    api_key=os.getenv("OPENAI_API_KEY") if not USE_OLLAMA else None,
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)


chunk_types = [
    "recursive", 
    "semantical", 
    "propositional",
]

# change variables below to change between the embedding models and chunk types
used_model = embedding_model_name[0]
used_reranker_model = reranker_models[0]
collection_name = used_model.lower()
collection_name = re.sub(r'[^a-zA-Z0-9]', '_', collection_name)
collection_name = collection_name + "_" + chunk_types[0]

try:
    collection = client.get_collection(name=collection_name)
except Exception as e:
    print(f"Warning: Could not load collection {collection_name}: {e}")
    collection = None

# make sure it use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# embedding_model = AutoModel.from_pretrained(used_model, trust_remote_code=True)
embedding_model = AutoModel.from_pretrained(used_model, trust_remote_code=True, cache_dir="./embedding_models/hub").to(device)
embedding_model_tokenizer = AutoTokenizer.from_pretrained(used_model)

# embedding_model.eval() 

# https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base

reranker_revision = "4e88bd5dec38b6b9a7e623755029fc124c319d67"
reranker = AutoModelForSequenceClassification.from_pretrained(used_reranker_model, trust_remote_code=True, torch_dtype=torch.float16, cache_dir="./embedding_models/hub", revision=reranker_revision).to(device)
reranker_tokenizer = AutoTokenizer.from_pretrained(used_reranker_model)
# reranker.eval()

state_list = []
state = {
    "query_id" : "",
    "query_text": "",
    "query_decomposer_or_rephraser": [],
    "query_hyde": [],
    "retrieved_chunk": [],
    "reranked_chunk": [],
    "filtered_reranked_chunk": [],
    "llm_answer": [],
    "first_answer_sufficient": [],
    "extra_query_plan": [],
    "extra_retrieved_context": [],
    "reranked_extra_context": [],
    "filtered_reranked_extra_context": [],
    "llm_answer_with_extra_context": [],
    "second_answer_sufficient": [],
    "pubmed_advanced_search_query": [],
    "web_context_extract": [],
    "reranked_web_context": [],
    "llm_answer_with_web_context_extra_content": [],
    "third_answer_sufficient": [],
    "final_answer_with_description_from_chunks": [],
    "final_answer_with_description_from_llm": [],
    "context_window_exceed": [],
    "summarize_context": [], # might be useful when the context more than model limitation. But since we use mixtral I think we dont need it, it has 32k context length. 
}

def query_error_handler(chain, parameters):
    # so naive but works in general, try 10 times every 10 seconds.
    for i in range(0, 10):
        try:
            results = chain.invoke(parameters)
            return results
        except Exception as e:
            print('Exception during query LLM, probably API limit.')
            print(e)
            time.sleep(10) # wait for API to replenish

def run_query_baseline(given_question, given_prompt):
    prompt = ChatPromptTemplate.from_messages([(
                "system",
                given_prompt
            ),
        ]
    )
    
    chain = prompt | llm 
    parameters = {"given_question":given_question}

    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def run_query_expansion(given_question):
    chain = QUERY_EXPANSION_PROMPT | llm
    parameters = {"given_question":given_question}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def run_query_hyde(given_question):
    chain = HYDE_EXPANSION_PROMPT | llm
    parameters = {"given_question":given_question}
    result = query_error_handler(chain, parameters)
    print(f'hyde: {result}')
    return json_repair.loads(result.content)

def retrieve_context(given_question, amount_to_retrieve):
    if collection is None:
        print("Warning: No collection available for retrieval")
        return []
    
    # Using sentence transformers
    # query_embedding = embedding_model.encode([given_question])

    # Tokenize the input
    inputs = embedding_model_tokenizer([given_question], padding=True, truncation=True, return_tensors="pt").to(device)

    # Pass through the model
    with torch.no_grad():
        outputs = embedding_model(**inputs)

    # Extract embeddings
    # For sentence-level embeddings, use `outputs.pooler_output` (if available)
    if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
        query_embedding = outputs.pooler_output
    else:
        # Otherwise, apply mean pooling on token embeddings
        token_embeddings = outputs.last_hidden_state  # [batch_size, seq_length, hidden_dim]
        attention_mask = inputs['attention_mask']  # [batch_size, seq_length]

        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size())
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)

        query_embedding = sum_embeddings / sum_mask  # Final sentence embedding
        query_embedding = query_embedding / query_embedding.norm(dim=1, keepdim=True)
        query_embedding = query_embedding.cpu().detach().numpy()
        # print(query_embedding.numpy())  # Convert to NumPy if needed
    results = collection.query(query_embeddings=query_embedding, n_results=amount_to_retrieve)

    # print(results["documents"])
    
    # Assuming results is a dictionary with 'ids' and 'documents' keys
    formatted_results = []
    ids = results.get("ids", [])
    documents = results.get("documents", [])

    # Ensure both ids and documents have the same length
    for id_, document in zip(ids, documents):
        formatted_results.append({
            "query" : given_question,
            "id": id_,
            "document": document
        })
    return formatted_results

def retrieve_all_context_from_list_of_query(amount_to_retrieve):
    tempQuery = [state['query_text'], state['query_hyde']['answer']]
    tempRetrievedContext = []

    for item in state['query_decomposer_or_rephraser']['question']:
        tempQuery.append(item)

    for item in tempQuery:
        retrieved_contexts = retrieve_context(item, amount_to_retrieve)
        tempRetrievedContext.append(retrieved_contexts)
    
    return tempRetrievedContext

def rerank_contexts(contexts, amount_of_returned_chunks):
    reranked_contexts = []
    for item in tqdm(contexts, "reranking retrieved context"):
        query = item[0]['query']
        retrieved_contexts = item[0]['document']
        ids = item[0]['id']

        pairs = []
        for i in retrieved_contexts:
            pairs.append([query, i])
        
        with torch.no_grad():
            inputs = reranker_tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
            scores = reranker(**inputs, return_dict=True).logits.view(-1, ).float()
            # print(scores)  # Output will be like tensor([1.2315, 0.5923, 0.3041])

        # Step 1: Sort scores and get sorted indices
        sorted_indices = torch.argsort(scores, descending=True)

        # # Step 2: Map sorted indices back to the contexts
        sorted_contexts = [retrieved_contexts[i] for i in sorted_indices]

        # Step 3: Print sorted scores and corresponding contexts
        for index, i in enumerate(sorted_indices):
            if(index > amount_of_returned_chunks-1): # GET 5 top reranked chunks
                break
            # print(f"Score: {scores[i].item()}, ID: {ids[i]}, Context: {retrieved_contexts[i]}")
            obj = {
                "id": ids[i],
                "document": retrieved_contexts[i]
            }
            reranked_contexts.append(obj)
    
    return reranked_contexts

def filter_rerank_chunk(contexts, threshold):
    texts = []
    ids = []

    for group in contexts:
        for doc in group:
            if 'document' in doc and isinstance(doc['document'], list):
                combined_text = ' '.join(doc['document'])  # Combine the document list into a single string
                texts.append(combined_text)
                ids.append(doc['id'])  # Add the ID as is (list)

    # Ensure texts are correctly extracted before passing them to TfidfVectorizer
    if len(texts) > 0:
        # TF-IDF Vectorization
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(texts)

        # Print or return the TF-IDF matrix
        print(tfidf_matrix)

    else:
        print("No valid documents found for vectorization.")

    # Compute cosine similarity
    cosine_sim = cosine_similarity(tfidf_matrix)

    # Set to keep track of documents to be removed
    to_remove = set()

    # Compare each document with every other document
    for i in range(len(contexts)):
        if i in to_remove:
            continue  # Skip if this document is already marked for removal
        for j in range(i+1, len(contexts)):
            if j in to_remove:
                continue
            similarity = cosine_sim[i, j]
            if similarity >= threshold:
                to_remove.add(j)  # Mark the second document for removal

    # Remove documents marked for deletion
    filtered_documents = [doc for idx, doc in enumerate(contexts) if idx not in to_remove]

    # Display the filtered documents
    # print("Filtered documents:")
    # for doc in filtered_documents:
    #     print(f"ID: {doc['id']}, Document: {doc['document']}")
        
    return filtered_documents

def answer_with_given_chunks(given_question, contexts, mode='extraction'):
    if mode == 'extraction':
        chain = FORMATTING_FOR_EXTRACTION | llm
    else:
        chain = FORMATTING_FOR_RELATIONSHIP | llm

    parameters = {"given_question": given_question, "contexts": contexts}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def is_answer_sufficient(given_question, llm_answer):
    chain = IS_ANSWER_SUFFICIENT_PROMPT | llm
    result = chain.invoke({"given_question": given_question, "llm_answer": llm_answer})
    # print(f"is_sufficient: {result}")
    return json_repair.loads(result.content)

def retrieve_extra_contexts(extra_questions, amount_to_retrieve):
    extra_contexts = []
    for question in extra_questions:
        results = retrieve_context(question, amount_to_retrieve)
        extra_contexts.append(results)
    
    return extra_contexts

def convert_questions_to_pubmed_advanced_search(given_question):
    chain = CONVERT_QUESTION_TO_ADVANCED_PUBMED_SEARCH | llm
    parameters = {"given_question": given_question}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def pubmed_search(query, max_abstracts = 3):
    pubmed_abstract_contexts = []
    # Construct the search URL with keyword search and sorting by relevance
    search_url = f"https://pubmed.ncbi.nlm.nih.gov/?term={query.replace(' ', '+')}&sort=relevance"
    
    # Send GET request to PubMed search page
    response = requests.get(search_url)
    response.raise_for_status()  # Raise an error for bad responses
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Find all articles in the search results
    results = soup.find_all('article', class_='full-docsum')
    
    if not results:
        print("No results found.")
        return
    
    # Limit the number of abstracts to 3
    count = 0
    
    # Iterate through the results
    for article in results:
        if count >= max_abstracts:
            break  # Stop after 3 results
        
        title_tag = article.find('a', class_='docsum-title')
        if title_tag:
            title = title_tag.get_text(strip=True)
            link = f"https://pubmed.ncbi.nlm.nih.gov{title_tag['href']}"
            
            # Scrape the individual article page for the abstract
            article_response = requests.get(link)
            article_response.raise_for_status()
            article_soup = BeautifulSoup(article_response.text, 'html.parser')
            
            # Find the abstract
            abstract_tag = article_soup.find('div', class_='abstract-content')
            if abstract_tag:
                abstract = abstract_tag.get_text(strip=True)
                pubmed_abstract_contexts.append({'title': title, 'url': link, 'abstract': abstract})
                count += 1  # Increment the counter
            else:
                print("No abstract found.")
        else:
            print("No title available")
    
    return pubmed_abstract_contexts

def format_answer_with_description(given_question, answer):
    chain = FORMAT_ANSWER_WITH_DESCRIPTION_PROMPT | llm
    parameters = {"given_question": given_question, "answer": answer}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def format_answer_with_description_using_retrieved_contexts(given_question, answer, contexts, disease, mode='extraction'):
    if mode == 'extraction':
        chain = FORMATTING_FOR_EXTRACTION | llm
    else:
        chain = FORMATTING_FOR_RELATIONSHIP | llm

    parameters = {"given_question": given_question, "answer": answer, "contexts": contexts, "disease": disease}
    result = query_error_handler(chain, parameters)
    return json_repair.loads(result.content)

def run_rag_pipeline(mode='extraction', embedding_model=embedding_model, reranker_model=reranker, chunking="semantic", specific_identifier="None", query=None, disease_of_interest="Laryngeal Cancer", amount_of_retrieved_reranked_chunks=1, amount_of_retrieved_chunks=1):
    state['query_id'] = 0
    state['query_text'] = query

    print(f'query: {query}')

    if(mode == 'relationship'): 
        query = f"""What are the possible relationships between the first variable (parent / cause) and the second variable (child / effect).\n {query}""" 
    
    state['query_decomposer_or_rephraser'] = run_query_expansion(state['query_text'])
    print(f"Expanding query: {state['query_decomposer_or_rephraser']}")

    state['query_hyde'] = run_query_hyde(state['query_text'])
    print(f"Generating HyDe: {state['query_hyde']}")

    state['retrieved_chunk'] = retrieve_all_context_from_list_of_query(amount_of_retrieved_chunks)
    print(f"Retrieving {len(state['retrieved_chunk']) * amount_of_retrieved_chunks} Chunk")

    # when we try to use reranking, turns out we hit lots of API limit from groq, causing significant drop in user experience
    # we also change the amount of retrieved chunk for only one to two chunks.
    # state['reranked_chunk'] = rerank_contexts(state['retrieved_chunk'], amount_of_returned_chunks=amount_of_retrieved_reranked_chunks)
    # print(f"Reranking Chunk: {len(state['reranked_chunk'])}")

    state['filtered_reranked_chunk'] = filter_rerank_chunk(state['retrieved_chunk'], 0.9)
    # state['filtered_reranked_chunk'] = filter_rerank_chunk(state['reranked_chunk'], 0.9)
    print(f"Filtering reranked chunk: {len(state['filtered_reranked_chunk'])}")

    state['llm_answer'] = answer_with_given_chunks(state['query_text'], state['filtered_reranked_chunk'], mode=mode)
    print(f"First Answer: {state['llm_answer']}")

    state['first_answer_sufficient'] = is_answer_sufficient(state['query_text'], state['llm_answer'])
    print(f"First Answer Sufficient: {state['first_answer_sufficient']}")

    if(state['first_answer_sufficient']['is_sufficient'] == 'no'):
        state['extra_retrieved_context'] = retrieve_extra_contexts(state['first_answer_sufficient']['questions'], amount_of_retrieved_chunks)
        print(f"Next query: {state['extra_retrieved_context']}")

        # state['reranked_extra_context'] = rerank_contexts(state['extra_retrieved_context'], amount_of_retrieved_reranked_chunks)
        # print(f"Reranking {len(state['reranked_extra_context'])} chunks")

        state['filtered_reranked_extra_context'] = filter_rerank_chunk(state['extra_retrieved_context'], 0.9)
        # state['filtered_reranked_extra_context'] = filter_rerank_chunk(state['reranked_extra_context'], 0.9)
        print(f"Filtering reranked chunks {len(state['filtered_reranked_extra_context'])}")

        state['llm_answer_with_extra_context'] = answer_with_given_chunks(given_question=state['query_text'], contexts=[state['filtered_reranked_extra_context'], state['filtered_reranked_chunk']], mode=mode)
        print(f"Second Answer: {state['llm_answer_with_extra_context']}")
        
        # state['second_answer_sufficient'] = is_answer_sufficient(state['query_text'], state['llm_answer_with_extra_context'])
        # if(state['second_answer_sufficient']['is_sufficient'] == 'no'):
        #     state['pubmed_advanced_search_query'] = convert_questions_to_pubmed_advanced_search(state['second_answer_sufficient']['questions'])
        #     print(state['pubmed_advanced_search_query'])

        #     state['web_context_extract'] = pubmed_search(state['pubmed_advanced_search_query']['pubmed_advanced_query'])
        #     print(f"Got {len(state['web_context_extract'])} abstract from Pubmed")
        #     print(state['web_context_extract'])

        #     state["llm_answer_with_web_context_extra_content"] =  answer_with_given_chunks(state['query_text'], state['web_context_extract'],  mode=mode)
        #     print(state["llm_answer_with_web_context_extra_content"])

        #     state["third_answer_sufficient"] = is_answer_sufficient(state['query_text'], state['llm_answer_with_web_context_extra_content'])
        #     print(state["third_answer_sufficient"])

        #     if(state['third_answer_sufficient']['is_sufficient'] == 'no'):
        #         return {"extracted_json":state["llm_answer_with_web_context_extra_content"]}
            # else:
            #     # state['final_answer_with_description'] = format_answer_with_description(state['query_text'], state['llm_answer_with_web_context_extra_content'])
            #     print(f"Final Answer: {state['final_answer_with_description']}")
        # else:
    #         state['final_answer_with_description'] = format_answer_with_description_using_retrieved_contexts(state['query_text'], state['llm_answer_with_extra_context'], [state['filtered_reranked_extra_context'], state['filtered_reranked_chunk']], disease=disease_of_interest, mode=mode)
    #         print(f"Final Answer: {state['final_answer_with_description']}")
            # return {"extracted_json": state['llm_answer_with_extra_context']}
    else: 
    #     # state['final_answer_with_description'] = format_answer_with_description_using_retrieved_contexts(state['query_text'], state['llm_answer'], state['filtered_reranked_chunk'], disease=disease)
    #     state['final_answer_with_description'] = format_answer_with_description_using_retrieved_contexts(state['query_text'], state['llm_answer'], state['filtered_reranked_chunk'], disease=disease_of_interest, mode=mode)
    #     print(f"Final Answer: {state['final_answer_with_description']}")
        # return state['final_answer_with_description']
        return {"extracted_json": state['llm_answer']}

