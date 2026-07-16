import gradio as gr
from huggingface_hub import InferenceClient

# Note: If the full DeepSeek-R1 throws an availability/size error, 
# try swapping to a distilled version like: "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
client = InferenceClient("deepseek-ai/DeepSeek-R1")

def respond(message, history):
    messages = [{"role": "system", "content": "You are a friendly chatbot."}]
    
    # Properly format Gradio's history pairs into API-friendly dictionaries
    for val in history:
        if val[0]:
            messages.append({"role": "user", "content": val[0]})
        if val[1]:
            messages.append({"role": "assistant", "content": val[1]})
            
    messages.append({"role": "user", "content": message})
    
    response = ""
    
    # Use 'chunk' to avoid overwriting your 'message' parameter
    for chunk in client.chat_completion(
        messages, 
        max_tokens=200, 
        temperature=0, 
        stream=True
    ):
        # API chunks can sometimes return None, so we fallback to an empty string
        token = chunk.choices[0].delta.content or ""
        response += token
        yield response

chat_theme = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="purple",
    neutral_hue="gray",
    spacing_size="lg",
    radius_size="lg"
).set(
    # Input area
    input_background_fill="*neutral_50",
    input_border_color_focus="*primary_300",
    # Button styling
    button_primary_background_fill="*primary_500",
    button_primary_background_fill_hover="*primary_400"
)

chatbot = gr.ChatInterface(respond)

chatbot.launch(ssr_mode=False, theme=chat_theme)