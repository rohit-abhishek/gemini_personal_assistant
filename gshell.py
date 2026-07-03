import os
import sys
import sqlite3
import json
import subprocess
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv(override=True)

# Path configuration near your script
DB_PATH = os.path.join(os.path.dirname(__file__), "gemini_memory.db")
def init_db():
    """Initializes the database and runs a cleanup routine for data older than 30 days."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Create tables if they don't exist - coversation history for all conversations we had
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            role TEXT,
            content TEXT
        )
    ''')

    # 2. Create table for vector memories for conversation which are vectorized because of certain keywords
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS vector_memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, -- Added timestamp tracking here
            content TEXT,
            embedding TEXT
        )
    ''')
    
    # 2. RUN AUTOPRUNE: Wipes out conversational chatter older than 180 days
    # SQLite uses UTC time by default for CURRENT_TIMESTAMP
    cursor.execute("""
        DELETE FROM conversation_history 
        WHERE timestamp < datetime('now', '-180 days')
    """)
    
    # Optional: If you ever DO want to clear out ideas/facts older than 6 months:
    # cursor.execute("DELETE FROM vector_memories WHERE timestamp < datetime('now', '-180 days')")
    
    # 3. Optimize the file size on disk after deletions
    # cursor.execute("VACUUM")
    
    conn.commit()
    conn.close()


def save_interaction(client, role, content):
    """Saves the conversation to history and generates a memory embedding if it's important."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO conversation_history (role, content) VALUES (?, ?)", (role, content))
    
    # If the user explicitly states a preference, fact, or idea, create a long-term memory chunk
    if role == "user" and any(keyword in content.lower() for keyword in ["remember", "idea", "my name", "path", "prefer", "always"]):
        try:
            # Generate embedding using Gemini Text Embedding Model
            response = client.models.embed_content(
                model="gemini-embedding-2",
                contents=content
            )
            embedding_vector = response.embeddings[0].values
            cursor.execute(
                "INSERT INTO vector_memories (content, embedding) VALUES (?, ?)",
                (content, json.dumps(embedding_vector))
            )
        except Exception as e:
            print(f"embedding failed for this conversation {e}")
            pass # Keep moving silently if embedding fails
            
    conn.commit()
    conn.close()

def retrieve_context(client, user_query, top_k=3):
    """Performs local RAG vector search across stored memories using Cosine Similarity."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT content, embedding FROM vector_memories")
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        return ""
        
    try:
        # Embed the incoming user query
        query_resp = client.models.embed_content(model="gemini-embedding-2", contents=user_query)
        query_vec = np.array(query_resp.embeddings[0].values)
        
        scored_memories = []
        for content, emb_str in rows:
            emb_vec = np.array(json.loads(emb_str))
            # Calculate Cosine Similarity
            similarity = np.dot(query_vec, emb_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(emb_vec))
            scored_memories.append((similarity, content))
            
        # Sort by highest similarity
        scored_memories.sort(key=lambda x: x[0], reverse=True)
        relevant_chunks = [item[1] for item in scored_memories[:top_k] if item[0] > 0.6] # 0.6 threshold
        
        if relevant_chunks:
            return "\n[RELEVANT RETRIEVED PAST CONTEXT]:\n" + "\n".join(f"- {c}" for c in relevant_chunks) + "\n"
    except Exception as e:
        print(f"⚠️ Memory retrieval error: {e}")
        
    return ""

def main():
    if "GEMINI_API_KEY" not in os.environ:
        print("❌ Error: GEMINI_API_KEY environment variable not set.")
        sys.exit(1)
        
    client = genai.Client()
    init_db()
    
    base_system_instruction = (
        "You are an interactive, local terminal personal assistant. The user is chatting with you "
        "inside a live terminal session. You handle system tasks, scripting, file management, or general questions.\n\n"
        "You are equipped with a dynamic long-term memory via RAG. Use the provided '[RELEVANT RETRIEVED PAST CONTEXT]' "
        "block at the end of the prompt to tailor your commands, paths, and preferences automatically.\n\n"
        "CRITICAL RULES:\n"
        "1. If a task requires execution (writing a file, running a command, reading a file), "
        "your response must start with the token [CMD] followed immediately by the exact executable code or shell command.\n"
        "2. If the user is just chatting or explaining, do NOT use [CMD].\n"
        "3. Keep non-command responses concise and conversational."
    )
    
    print("🤖 Gemini RAG-Powered Shell Interface Activated.")
    print("Type your requests below. Type 'exit' to quit.\n")
    
    while True:
        try:
            user_input = input("gshell ❯ ").strip()
            if not user_input:
                continue
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
                
            # 1. Fetch relevant memories from local DB
            past_context = retrieve_context(client, user_input)
            
            # 2. Append context seamlessly into the prompt dynamic envelope
            compiled_prompt = f"{user_input}\n{past_context}"
            
            # Using single generation or stateless turn to explicitly pass updated RAG context injectors
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=compiled_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=base_system_instruction,
                    temperature=0.2
                )
            )
            response_text = response.text.strip()
            
            # Save transaction logs
            save_interaction(client, "user", user_input)
            
            if response_text.startswith("[CMD]"):
                proposed_command = response_text.replace("[CMD]", "").strip()
                print(f"\n🤖 [Proposed Action]:\n{proposed_command}\n")
                confirm = input("Execute? (y/N): ").strip().lower()
                
                if confirm == 'y':
                    if "\n" in proposed_command and not proposed_command.startswith(("if", "for", "while")):
                        temp_filename = "temp_gemini_script.py"
                        with open(temp_filename, "w") as f:
                            f.write(proposed_command)
                        result = subprocess.run([sys.executable, temp_filename], capture_output=True, text=True)
                        os.remove(temp_filename)
                    else:
                        result = subprocess.run(proposed_command, shell=True, capture_output=True, text=True)
                        
                    if result.stdout:
                        print(f"\n[Output]:\n{result.stdout}")
                    if result.stderr:
                        print(f"\n[Error]:\n{result.stderr}")
                    save_interaction(client, "assistant", f"[Executed Command]: {proposed_command}")
                else:
                    print("❌ Cancelled.\n")
            else:
                print(f"\n🤖: {response_text}\n")
                save_interaction(client, "assistant", response_text)
                
        except (KeyboardInterrupt, SystemExit):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}\n")

if __name__ == "__main__":
    main()