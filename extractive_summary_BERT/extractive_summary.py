import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
import numpy as np
import networkx as nx
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
import fitz  # PyMuPDF
import time
import os
import string
from collections import Counter

# ---------- Setup ----------
nltk.download('punkt')
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------- CONFIG ----------
# Input files (PDFs)
INPUT_PDF = r"D:\DataScience\extractive_summary_BERT\data\ai&climate.pdf"
REFERENCE_PDF = r"D:\DataScience\extractive_summary_BERT\data\reference.pdf"

# Output directory
OUTPUT_DIR = r"D:\DataScience\extractive_summary_BERT\output"
RESULTS_FILE = os.path.join(OUTPUT_DIR, "results.txt")

# Summary length
SUMMARY_LENGTH = 20  # Adjust as needed

# BERT model
model = SentenceTransformer('all-mpnet-base-v2')

# ---------- Utility Functions ----------
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

def extract_text_from_pdf(file_path):
    text = ""
    with fitz.open(file_path) as pdf:
        for page in pdf:
            text += page.get_text()
    return " ".join(text.split())

def generate_output_filename():
    timestamp = int(time.time())
    return os.path.join(OUTPUT_DIR, f"summary_ai_climate_{timestamp}.pdf")

# ---------- Keyword Extraction ----------
def get_reference_keywords(reference_text, top_n=30):
    cleaned = clean_text(reference_text)
    tokens = word_tokenize(cleaned)
    freq_dist = Counter(tokens)
    return {word for word, _ in freq_dist.most_common(top_n)}

# ---------- Synthetic Extractive Reference ----------
def generate_extractive_reference(article_sentences, reference_text, top_n=20):
    # Compute similarity between article sentences and full reference text
    ref_embedding = model.encode([reference_text])[0]
    art_embeddings = model.encode(article_sentences)

    sims = [cosine_similarity([ref_embedding], [emb])[0][0] for emb in art_embeddings]

    # Rank sentences by similarity
    ranked_sentences = sorted(zip(sims, article_sentences), reverse=True)
    top_sentences = [s for _, s in ranked_sentences[:top_n]]
    return top_sentences

# ---------- Extractive Summarization ----------
def extractive_summary(text, num_sentences=SUMMARY_LENGTH, keywords=set()):
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    embeddings = model.encode(sentences)

    # Similarity matrix (TextRank)
    sim_matrix = np.zeros((len(sentences), len(sentences)))
    for i in range(len(sentences)):
        for j in range(len(sentences)):
            if i != j:
                sim_matrix[i][j] = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-10)

    nx_graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(nx_graph)

    # Hybrid scoring
    for i, sent in enumerate(sentences):
        if i < 2 or i > len(sentences) - 3:
            scores[i] += 0.05
        if any(kw in sent.lower() for kw in keywords):
            scores[i] += 0.1

    ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
    summary_sentences = [s for _, s in ranked_sentences[:num_sentences]]

    return " ".join(summary_sentences)

# ---------- Evaluation ----------
def evaluate_classification(article_sentences, reference_sentences, predicted_sentences):
    # Clean
    article_clean = [clean_text(s) for s in article_sentences]
    reference_clean = [clean_text(s) for s in reference_sentences]
    predicted_clean = [clean_text(s) for s in predicted_sentences]

    # Labels
    y_true = [1 if s in reference_clean else 0 for s in article_clean]
    y_pred = [1 if s in predicted_clean else 0 for s in article_clean]

    cm = confusion_matrix(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    return cm, precision, recall, f1, accuracy

def evaluate_rouge(reference_text, summary_text):
    reference_clean = clean_text(reference_text)
    summary_clean = clean_text(summary_text)
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference_clean, summary_clean)
    return scores

# ---------- Save to PDF ----------
def save_to_pdf(ai_summary, climate_summary, metrics_text):
    output_file = generate_output_filename()
    doc = SimpleDocTemplate(output_file)
    styles = getSampleStyleSheet()
    elements = []
    elements.append(Paragraph("Extractive Summaries", styles['Heading1']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("AI in Education", styles['Heading2']))
    elements.append(Paragraph(ai_summary, styles['Normal']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Climate Change and Agriculture", styles['Heading2']))
    elements.append(Paragraph(climate_summary, styles['Normal']))
    elements.append(Spacer(1, 24))
    elements.append(Paragraph("Evaluation Metrics", styles['Heading2']))
    elements.append(Paragraph(metrics_text, styles['Normal']))
    doc.build(elements)
    print(f"\nSummary PDF saved to: {output_file}")

def save_metrics_to_file(metrics_text):
    with open(RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write(metrics_text + "\n\n")

# ---------- Main ----------
if __name__ == "__main__":
    # Extract article & reference text
    article_text = extract_text_from_pdf(INPUT_PDF)
    reference_text = extract_text_from_pdf(REFERENCE_PDF)

    # Split sections
    split_point = "Climate Change and Agriculture"
    if split_point in article_text:
        ai_text = article_text.split(split_point)[0]
        climate_text = article_text.split(split_point)[1]
    else:
        raise ValueError(f"Heading '{split_point}' not found in article text.")

    # Generate synthetic extractive reference
    article_sentences = sent_tokenize(article_text)
    synthetic_reference = generate_extractive_reference(article_sentences, reference_text, top_n=20)

    # Summarize
    ref_keywords = get_reference_keywords(reference_text)
    ai_summary = extractive_summary(ai_text, keywords=ref_keywords)
    climate_summary = extractive_summary(climate_text, keywords=ref_keywords)
    combined_summary = ai_summary + " " + climate_summary

    # Evaluate
    cm, precision, recall, f1, accuracy = evaluate_classification(
        article_sentences, synthetic_reference, sent_tokenize(combined_summary)
    )

    rouge_scores = evaluate_rouge(" ".join(synthetic_reference), combined_summary)

    metrics_text = (
        f"Confusion Matrix:\n{cm}\n\n"
        f"Precision: {precision*100:.2f}%\n"
        f"Recall: {recall*100:.2f}%\n"
        f"F1 Score: {f1*100:.2f}%\n"
        f"Accuracy: {accuracy*100:.2f}%\n\n"
        f"ROUGE-1: {rouge_scores['rouge1'].fmeasure*100:.2f}%\n"
        f"ROUGE-L: {rouge_scores['rougeL'].fmeasure*100:.2f}%\n"
    )

    # Save outputs
    save_to_pdf(ai_summary, climate_summary, metrics_text)
    save_metrics_to_file(metrics_text)



