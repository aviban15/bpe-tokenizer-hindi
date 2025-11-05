import gradio as gr
from encoder import Encoder

# Initialize the encoder
encoder = Encoder(model_path='model/encoder.json', vocab_path='model/vocab.bpe')

def encode_text(text):
    """
    Encodes the input text and returns the token ids.
    """
    if not text:
        return []
    return encoder.encode(text)

def decode_text(ids):
    """
    Decodes the input token ids and returns the text.
    """
    if not ids:
        return ""
    try:
        # Convert string of ids to list of ints
        id_list = [int(i.strip()) for i in ids.split(',')]
        return encoder.decode(id_list)
    except (ValueError, TypeError):
        return "Invalid input: Please provide a comma-separated list of integers."

def round_trip_test(text):
    """
    Performs a round-trip test (encode then decode) and returns the result.
    """
    if not text:
        return "", ""
    encoded = encode_text(text)
    decoded = encoder.decode(encoded)
    return f"Encoded: {encoded}", f"Decoded: {decoded}"

# Gradio interface
with gr.Blocks(theme=gr.themes.Base(primary_hue="slate", secondary_hue="slate")) as demo:
    gr.Markdown("# Hindi BPE Tokenizer")
    
    with gr.Tab("Encode/Decode"):
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(label="Enter Hindi Text to Encode")
                encode_button = gr.Button("Encode")
                encoded_output = gr.Textbox(label="Encoded Token IDs", interactive=False)
            with gr.Column():
                ids_input = gr.Textbox(label="Enter Token IDs to Decode (comma-separated)")
                decode_button = gr.Button("Decode")
                decoded_output = gr.Textbox(label="Decoded Text", interactive=False)
        
        encode_button.click(encode_text, inputs=text_input, outputs=encoded_output)
        decode_button.click(decode_text, inputs=ids_input, outputs=decoded_output)

    with gr.Tab("Round-trip Test"):
        with gr.Row():
            with gr.Column():
                round_trip_input = gr.Textbox(label="Enter Hindi Text for Round-trip Test")
                round_trip_button = gr.Button("Run Test")
            with gr.Column():
                round_trip_encoded_output = gr.Textbox(label="Encoded", interactive=False)
                round_trip_decoded_output = gr.Textbox(label="Decoded", interactive=False)

        round_trip_button.click(
            round_trip_test,
            inputs=round_trip_input,
            outputs=[round_trip_encoded_output, round_trip_decoded_output]
        )

if __name__ == "__main__":
    demo.launch()