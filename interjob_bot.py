import torch
import os
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, TextStreamer
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

class InterJobBot:
    def __init__(self):
        # PATHS (Relative to where run_bot.py is)
        self.model_path = os.getenv("MODEL_PATH", "./model")
        self.vector_path = os.getenv("VECTOR_PATH", "./interjob_brain_full")
        self.chain = None
        
        self._load_resources()

    def _load_resources(self):
        print(f"🚀 Initializing InterJob Enterprise System...")

        # 1. LOAD KNOWLEDGE BASE (The Brain)
        print("   - Loading Knowledge Index...")
        if not os.path.exists(self.vector_path):
            raise FileNotFoundError(f"❌ Critical Error: '{self.vector_path}' not found.")
            
        try:
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            # allow_dangerous_deserialization is required for local pickle files
            vectorstore = FAISS.load_local(self.vector_path, embeddings, allow_dangerous_deserialization=True)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        except Exception as e:
            print(f"❌ Failed to load Knowledge Base: {e}")
            sys.exit(1)

        # 2. LOAD MODEL (The Body)
        print("   - Loading AI Model from Disk...")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Critical Error: '{self.model_path}' not found.")

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                local_files_only=True
            )
        except Exception as e:
            print(f"❌ Failed to load Model: {e}")
            print("👉 Tip: Check if your filenames in ./model match 'model.safetensors.index.json'")
            sys.exit(1)

        # Streamer for Matrix-style fast typing
        self.streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.3, # Precision mode
            repetition_penalty=1.1,
            return_full_text=False,
            streamer=self.streamer 
        )
        llm = HuggingFacePipeline(pipeline=pipe)

        # 3. BUILD THE BRAIN (RAG Chain)
        template = """You are the **InterJob AI Support Specialist**.
Your goal is to provide accurate, professional assistance.

RULES:
1. **Zero Hallucination:** Answer ONLY using the Context below. If unknown, say "I don't have that information."
2. **Professionalism:** Be polite, concise, and helpful.
3. **No Artifacts:** Do not say "→ Action:".

CONTEXT:
{context}
 
User: {input}
"""
        prompt = PromptTemplate(template=template, input_variables=["context", "input"])
        
        qa_chain = create_stuff_documents_chain(llm, prompt)
        self.chain = create_retrieval_chain(retriever, qa_chain)
        print("✅ System Online: Ready to serve.")

    def chat(self, user_input):
        print("\nBot: ", end="")
        # The streamer handles the printing directly to console
        self.chain.invoke({"input": user_input})
        print("-" * 50)

    def query(self, user_input: str):
        """Return a text answer for the given user_input (non-interactive use).

        This is used by the web API layer, instead of printing directly to the console.
        """
        result = self.chain.invoke({"input": user_input})
        # LangChain retrieval chains usually return a dict with an 'answer' key
        if isinstance(result, dict) and "answer" in result:
            return result["answer"]
        return str(result)