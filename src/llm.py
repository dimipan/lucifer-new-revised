import time
import json
import re
from typing import Dict

# 1. Document loaders are still safe in community (for now)
from langchain_community.document_loaders import PyPDFLoader, JSONLoader

# 2. Chroma now has its own dedicated partner package
from langchain_chroma import Chroma

# 3. OllamaEmbeddings moved to langchain_ollama alongside ChatOllama
from langchain_ollama import OllamaEmbeddings, ChatOllama

# 4. Runnables and Prompts have been moved to langchain_core
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

"""
Focuses on a straightforward classification of locations into "HAZ" (Hazard) or "POI" (Point of Interest).
No coordinates are retrieved or included in the response.
No predefined output schema is used, as the response is a simple JSON with locations and their categories.
simpler and more focused on basic location classification than the llm exists in the `main` branch.
"""

### A class that processes disaster-related inputs and classifies locations as either points of interest (POI) or hazards (HAZ) using LLM and vector store capabilities.
class DisasterResponseAssistant:
    def __init__(self, data_path, data_type, model_name="gemma2", embedding_model='nomic-embed-text', collection_name="rag-chroma"):
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.data_path = data_path
        self.data_type = data_type
        
        self.llm = ChatOllama(model=self.model_name, max_tokens=256, temperature=0)
        self._load_documents()
        self._create_vectorstore()
        self._create_retriever()
        
        self.hazard_coordinates = []
        self.poi_coordinates = []
    
    # Load documents from either PDF or JSON sources.
    def _load_documents(self):
        """Load documents from either PDF or JSON sources."""
        if self.data_type == 'pdf':
            self.loader = PyPDFLoader(self.data_path)
            self.data = self.loader.load_and_split()
        elif self.data_type == 'json':
            self.loader = JSONLoader(file_path=self.data_path, jq_schema='.', text_content=False)
            self.data = self.loader.load()
        else:
            raise ValueError("Unsupported document type. Please choose either 'pdf' or 'json'.")

    # Create a vector store from the loaded documents using specified embeddings.
    def _create_vectorstore(self):
        self.vectorstore = Chroma.from_documents(
            documents=self.data,
            collection_name=self.collection_name,
            embedding=OllamaEmbeddings(model=self.embedding_model),
        )

    # Initialize the retriever for the vector store.
    def _create_retriever(self):
        self.retriever = self.vectorstore.as_retriever()


    def generate_response(self, verbal_input: str) -> Dict:
        start_time = time.time()

        prompt_template = """Task: Analyze the provided verbal input to extract and classify mentioned locations.
Context: {context}

Rules:
1. Classify each location as "POI" (Point of Interest, e.g., safe, secure, supplies, command post, survivors, victims) or "HAZ" (Hazard, e.g., unsafe, restricted, fire, leak, collapse).
2. Use the "Context" (which includes a map layout) where needed to identify locations described by spatial relationships (e.g., "next to", "attached to", "by", etc.).
3. If the input contains corrections or updates (e.g., "Wait, no...", "my mistake..."), only classify the final, confirmed status of the location.
4. Include only locations that are explicitly mentioned or can be unambiguously identified from the context.
5. Output only the JSON object in the exact format shown below. Do not provide explanations or conversational text.

Example Output Format:
{{
    "locs": [
        {{"location": "hospital", "category": "HAZ"}},
        {{"location": "mall", "category": "POI"}}
    ]
}}

Verbal Input:
{verbal_input}
"""
        system_template = ChatPromptTemplate.from_template(prompt_template)
        output_parser = StrOutputParser()

        try:
            after_rag_chain = (
                {
                    "context": self.retriever, 
                    "verbal_input": RunnablePassthrough()
                }
                | system_template
                | self.llm
                | output_parser
            )
            
            # Get raw response
            raw_response = after_rag_chain.invoke(verbal_input)
            print(raw_response)
            
            # Extract content from AIMessage
            response_text = raw_response if isinstance(raw_response, str) else raw_response.content if hasattr(raw_response, 'content') else str(raw_response)
            
            # Remove markdown code blocks if present
            response_text = response_text.replace('```json', '').replace('```', '').strip()
            
            print(f"Cleaned response text:\n{response_text}")
            
            # Parse the JSON response
            try:
                parsed_response = json.loads(response_text)
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON response: {e}")
                print(f"Raw response text: {response_text}")
                raise
            
            end_time = time.time()
            time_taken = end_time - start_time
            print(f"Time taken to generate response: {time_taken:.2f} seconds")
            
            return parsed_response
            
        except Exception as e:
            print(f"Error type: {type(e)}")
            print(f"Error message: {str(e)}")
            if 'response_text' in locals():
                print(f"Response text at time of error: {response_text}")
            else:
                print("No response text was generated before the error occurred")
            raise