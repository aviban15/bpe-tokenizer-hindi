# Hindi BPE Tokenizer

A Byte Pair Encoding (BPE) tokenizer specifically designed for Hindi text processing. This tokenizer is trained on Hindi monolingual data and uses Devanagari script-aware regex patterns for optimal tokenization.

## 📊 Model Statistics

- **Training Data**: 5M characters from IITB Hindi monolingual corpus
- **Vocabulary Size**: 5,200 total tokens
- **Compression Ratio**: 9.04x (pre/post-merge tokens)
- **Character Set**: Devanagari script (Hindi)
- **Special Tokens**: Hindi punctuation (।), Devanagari numerals (०-९)

## 🚀 Features

- **Hindi-Optimized**: Specialized regex patterns for Devanagari script
- **Efficient Compression**: BPE algorithm provides good compression ratio
- **Round-trip Accuracy**: Verify round-trip encoding and decoding
- **Web Interface**: Gradio-based interactive demo
- **Lightweight**: Pure Python implementation with minimal dependencies

## 📁 Project Structure

```
├── src/
│   ├── encoder.py      # Core BPE encoder implementation
│   └── app.py          # Gradio web interface
├── model/
│   ├── encoder.json    # Trained BPE merges
│   └── vocab.bpe       # Vocabulary mappings
├── notebooks/
│   └── training.ipynb  # Training notebook with full pipeline
├── pyproject.toml      # Project configuration
└── README.md           # This file
```

## 🛠️ Installation

This project uses `uv` as the package manager. Make sure you have `uv` installed.

```bash
# Clone the repository
git clone <repository-url>
cd encoder-hindi

# Install dependencies
uv sync
```

## 💻 Usage

### Command Line Interface

Test the encoder directly:

```bash
uv run src/encoder.py
```

### Web Interface

Launch the interactive Gradio demo:

```bash
uv run src/app.py
```

This will start a web server where you can:
- Encode Hindi text to token IDs
- Decode token IDs back to text
- Perform round-trip tests to verify accuracy

## 🔧 Technical Details

### Regex Pattern

The tokenizer uses a specialized regex pattern optimized for Hindi text:

```python
r"""
[\p{Devanagari}]+                     # Devanagari letters/marks/diacritics
| [०-९]{1,3}                          # Devanagari digits, up to 3 in sequence
| [।]                                 # Hindi danda (end of sentence)
| \s*[\r\n]                           # Line breaks and whitespaces
| \s+(?!\S)                           # Isolated spaces
| \s+                                 # Any remaining spaces
"""
```

### Training Process

1. **Data Preprocessing**: 5M characters filtered from IITB Hindi corpus
2. **Tokenization**: Regex-based chunking into meaningful units
3. **BPE Training**: 4,944 merge operations (5,200 - 256 base tokens)
4. **Model Export**: Saved as JSON merges and BPE vocabulary

### Model Files

- **`model/encoder.json`**: Contains the learned BPE merge rules
- **`model/vocab.bpe`**: Maps token IDs to their byte representations

## 🧪 Training

The complete training pipeline is available in `notebooks/training.ipynb`. The notebook includes:

- Data loading and preprocessing
- Regex pattern development and testing
- BPE algorithm implementation
- Model training and evaluation
- Model artifact generation

To retrain the model:

1. Download the IITB Hindi monolingual dataset
2. Place the data file in the appropriate directory
3. Run the training notebook cells sequentially

## 📚 Dependencies

- **Python**: >=3.11
- **regex**: For Devanagari-aware text processing
- **gradio**: For the web interface
- **tqdm**: For training progress bars (in notebook)

## 🤝 Examples

The web interface includes several example sentences including:

- "यह एक परीक्षण वाक्य है।" (This is a test sentence.)
- "आज मौसम बहुत अच्छा है।" (Today's weather is very good.)

## 📝 License

This project is licensed under the [MIT License](LICENSE).