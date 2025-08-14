Extractive Summarization Tool


Overview

This project implements an extractive summarization technique to generate concise summaries from longer documents by selecting the most important sentences from the original text. 
The solution is designed to meet the internship task requirements:
- Achieve minimum 70% accuracy
- Showcase confusion matrix, precision, recall, and F1-score
- Work with PDF inputs and save summaries + metrics to PDF & text files

Features

- Extractive Summarization using BERT embeddings (all-mpnet-base-v2) and TextRank
- Keyword boosting to prioritize relevant sentences
- Automatic section splitting (AI in Education & Climate Change sections)
- Evaluation Metrics:
  - Confusion Matrix
  - Precision, Recall, F1 Score, Accuracy
  - ROUGE-1 & ROUGE-L scores
- Output Formats:
  - PDF report with summaries and metrics
  - Text log file (results.txt) for metrics
- Compression Ratio: Summaries are ~10–15% of original document length

Project Structure

D:\DataScience\extractive_summary_BERT\
?
??? data\
?   ??? ai&climate.pdf           # Input article
?   ??? reference.pdf            # Reference summary
?
??? src\
?   ??? extractive_summary.py    # Main summarization + evaluation code
?   ??? summarization_notebook.ipynb # Jupyter notebook (demo/training version)
?
??? output\
?   ??? summary_ai_climate_<timestamp>.pdf  # Generated summary + metrics
?   ??? results.txt                         # Metrics log
?
??? requirements.txt             # Python dependencies
??? README.txt                    # Project explanation and instructions

Installation
1. Clone Repository
   git clone <your-repo-link>
   cd extractive_summary_BERT

2. Install Dependencies
   pip install -r requirements.txt

Usage

1. Prepare Input
Place your input PDF and reference summary in the `data/` folder:
data/ai&climate.pdf
data/reference.pdf

2. Run Summarizer
Navigate to `src` folder and execute:
cd src
python extractive_summary.py

3. Output
Summaries and metrics saved to:
output/summary_ai_climate_<timestamp>.pdf

Metrics also logged to:
output/results.txt

Evaluation Metrics

The tool evaluates generated summaries using:
- Confusion Matrix (TP, FP, TN, FN)
- Precision, Recall, F1 Score, Accuracy
- ROUGE-1 and ROUGE-L scores

Example Output:
Confusion Matrix:
[[51 22]
 [ 3 17]]

Precision: 43.59%
Recall: 85.00%
F1 Score: 57.63%
Accuracy: 73.12%

ROUGE-1: 63.85%
ROUGE-L: 21.64%

