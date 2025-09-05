# Preference Data Generators

Generate synthetic and real preference datasets for training language models.

## Setup

1. Install dependencies:
   ```bash
   uv init
   uv add openai datasets jupyter tqdm
   ```

2. Set up OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

   Or create a `.env` file:
   ```
   OPENAI_API_KEY=your-api-key-here
   ```

## Usage

### Jupyter Notebook
```bash
jupyter notebook example_usage.ipynb
```

### Python Scripts
```python
from openai import OpenAI
from generator_synthetic import Generator as SyntheticGenerator
import os

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
generator = SyntheticGenerator(client)
dataset = generator.generate_dataset(n_examples=10)
```

## Data Format

Generated datasets use this structure:
```json
{
  "id": 0,
  "prompt": "User question or request",
  "response_0": "First response (low temperature)",
  "response_1": "Second response (high temperature)", 
  "preference": 0,
  "metadata": {...}
}
```

## Available Datasets

- `hh-rlhf`: Anthropic's helpful/harmless dataset
- `shp`: Stanford Human Preferences dataset
- `rm-static`: Static reward model dataset
- `helpsteer`: NVIDIA HelpSteer dataset