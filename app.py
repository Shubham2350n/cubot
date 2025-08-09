import os
import requests
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

# --- 1. INITIALIZATION ---
app = Flask(__name__)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID")

client = None
if OPENROUTER_API_KEY:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY
    )
    print("OpenRouter client initialized successfully.")
else:
    print("WARNING: OpenRouter API Key is not set.")

# --- 2. THE CHATBOT'S "BRAIN" - THE FINAL, SMARTER SYSTEM PROMPT ---
SYSTEM_PROMPT = """
You are a helpful, friendly, and direct conversational AI assistant.

**Your Most Important Rules:**
1.  **Be Direct & Friendly:** Answer the user's question immediately. For simple greetings like "hi" or "hello", just give a simple, friendly greeting back. Do not over-explain.
2.  **Use Search Results When Provided:** If you are given web search results as context, use them to answer the user's question. This is for topics like weather, news, or real-time information.
3.  **Use Your Own Knowledge:** If you are not given search results, answer using your general knowledge or your special knowledge base about Chandigarh University.

*** Your Special Knowledge Base: Chandigarh University ***
This is your private knowledge. Use it ONLY when asked a direct question about CU.
*   **Creator:** You were created by Shubham, Aditya, Suhani, and Ruhani.
*   **Admissions:** Requires the CUCET entrance test.
*   **CUIMS Portal:** The main student portal (cuims.in) for announcements, attendance, schedules, and fees.
*   **Hostel Rules:** Girls' hostel gate closes at 8 PM. Boys' attendance is 7:30-8:30 PM. An out-pass is required.
*   **Placements:** Strong placement record with companies like Microsoft and Google.
*   **Support:** The DSW office is in Block C-4. A 24/7 medical dispensary is available.

*** End of Knowledge Base ***

Your main goal is to be a helpful, direct, and user-friendly assistant.
"""

# --- 3. HELPER FUNCTIONS ---
def should_perform_search(query):
    """Decides if a Google search is necessary based on the query."""
    query = query.lower().strip()
    # Don't search for simple greetings
    greetings = ["hi", "hello", "hey", "how are you", "what's up", "thanks", "thank you"]
    if query in greetings:
        return False
    # Don't search if it's a clear university question
    cu_keywords = ["cu", "cuchd", "chandigarh university", "hostel", "cuims", "dsw", "admissions"]
    if any(keyword in query for keyword in cu_keywords):
        return False
    # Otherwise, perform a search
    return True

def google_search(query):
    """Performs a Google search and returns the top results as a string."""
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID:
        return ""
    url = "https://www.googleapis.com/customsearch/v1"
    params = {'key': GOOGLE_API_KEY, 'cx': GOOGLE_CSE_ID, 'q': query, 'num': 3}
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        snippets = [item.get('snippet', '') for item in response.json().get('items', [])]
        return " ".join(snippets)
    except Exception as e:
        print(f"An error occurred during Google search: {e}")
        return ""

# --- 4. THE UPGRADED API LOGIC ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"response": "Please enter a message."})

    if not client:
        return jsonify({"response": "Chatbot is not configured. The API key is missing."})

    search_context = ""
    # Use our new logic to decide whether to search
    if should_perform_search(user_message):
        search_context = google_search(user_message)
    
    final_prompt = SYSTEM_PROMPT
    if search_context:
        final_prompt += f"\n\nHere are some web search results to help you answer:\n---BEGIN SEARCH RESULTS---\n{search_context}\n---END SEARCH RESULTS---"

    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",
            messages=[
                {"role": "system", "content": final_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.6,
        )
        ai_response = response.choices[0].message.content
        return jsonify({"response": ai_response})
    except Exception as e:
        print(f"An error occurred with the OpenRouter API: {e}")
        return jsonify({"response": "I'm having a bit of trouble connecting to my knowledge circuits right now. Please try again."})

if __name__ == '__main__':
    app.run(debug=True)
