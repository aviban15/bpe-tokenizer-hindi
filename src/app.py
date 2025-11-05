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
        # Convert string of ids to list of ints, handling optional brackets
        id_str = ids.strip()
        if id_str.startswith('[') and id_str.endswith(']'):
            id_str = id_str[1:-1]
        id_list = [int(i.strip()) for i in id_str.split(',')]
        return encoder.decode(id_list)
    except (ValueError, TypeError):
        return "Invalid input: Please provide a comma-separated list of integers."

def round_trip_test(text):
    """
    Performs a round-trip test (encode then decode) and returns the result.
    """
    if not text:
        return "", "", ""
    encoded = encode_text(text)
    decoded = encoder.decode(encoded)
    success = "✅ Round-trip passed" if decoded == text else "❌ Round-trip failed"
    return f"{encoded}", f"{decoded}", success

# Gradio interface
with gr.Blocks(theme=gr.themes.Base(primary_hue="stone", secondary_hue="stone")) as demo:
    gr.Markdown("# Hindi BPE Tokenizer")
    
    with gr.Tab("Encode/Decode"):
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(label="Enter Hindi Text to Encode", lines=3)
                encode_button = gr.Button("Encode")
                encoded_output = gr.Textbox(label="Encoded Token IDs", interactive=False, show_copy_button=True, lines=3)
            with gr.Column():
                ids_input = gr.Textbox(label="Enter Token IDs to Decode (comma-separated)", lines=3)
                decode_button = gr.Button("Decode")
                decoded_output = gr.Textbox(label="Decoded Text", interactive=False, show_copy_button=True, lines=3)

        encode_button.click(encode_text, inputs=text_input, outputs=encoded_output)
        decode_button.click(decode_text, inputs=ids_input, outputs=decoded_output)

    with gr.Tab("Round-trip"):
        with gr.Row():
            with gr.Column():
                round_trip_input = gr.Textbox(label="Enter Hindi Text for Round-trip Test", lines=3)
                round_trip_button = gr.Button("Run Test")
            with gr.Column():
                round_trip_encoded_output = gr.Textbox(label="Encoded", interactive=False, lines=3)
                round_trip_decoded_output = gr.Textbox(label="Decoded", interactive=False, lines=3)
                round_trip_status = gr.Markdown("")

        round_trip_button.click(
            round_trip_test,
            inputs=round_trip_input,
            outputs=[round_trip_encoded_output, round_trip_decoded_output, round_trip_status]
        )

    gr.Examples(
        examples=[
            "यह एक परीक्षण वाक्य है।",
            "आज मौसम बहुत अच्छा है।",
            "बिल गेट्स के पिता बिल गेट्स सीनियर थे",
            "मटरू की बिजली का मंडोला"
        ],
        inputs=text_input
    )

    def update_round_trip_input(text):
        return text
    text_input.change(update_round_trip_input, inputs=text_input, outputs=round_trip_input)

if __name__ == "__main__":
    demo.launch()