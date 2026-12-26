# Research Paper Title Generator

An AI-powered research title generation system using fine-tuned GPT-2.

## Overview
This project generates scientific research paper titles from research abstracts using Natural Language Processing and Transformer architecture.

## Features
- Abstract preprocessing
- GPT-2 fine-tuning
- Automatic title generation
- ROUGE evaluation
- Gradio interface

## Technologies
Python, PyTorch, GPT-2, Hugging Face Transformers, Pandas, Scikit-learn, ROUGE, Gradio.

## Dataset
Dataset: gfissore/arxiv-abstracts-2021

- Total selected samples: 1000
- Training samples: 900
- Testing samples: 100

## Model Training
- Model: GPT-2
- Epochs: 3
- Learning rate: 5e-5
- Batch size: 2
- Maximum sequence length: 256
- GPU: NVIDIA Tesla T4

## Evaluation Results

| Metric | Score |
|---|---:|
| ROUGE-1 | 0.2643 |
| ROUGE-2 | 0.0895 |
| ROUGE-L | 0.2322 |

## Visualizations

### Training and Validation Loss
![Training Loss](assets/training_loss.png)

### ROUGE Scores
![ROUGE Scores](assets/rouge_scores.png)

## Project Structure
- app.py
- requirements.txt
- research_title_evaluation.csv
- assets/
- README.md

## Installation

Clone the repository:

    git clone https://github.com/pailasruthi3/research-paper-title-generator.git

Install dependencies:

    pip install -r requirements.txt

Place the trained model files inside research_title_generator/.

Run:

    python app.py

## Limitations
- Training used only 1000 research papers.
- Generated titles may contain inaccurate scientific details.
- ROUGE scores indicate limited textual overlap.
- Validation loss did not improve significantly.

## Future Improvements
- Train using larger datasets.
- Experiment with hyperparameter tuning.
- Explore T5 and BART models.
- Improve semantic evaluation.

## Author
Paila Rani

B.Tech Artificial Intelligence and Data Science
