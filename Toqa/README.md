# WANAS – English Automatic Speech Recognition (ASR)

## Project Overview
This repository contains the English Automatic Speech Recognition (ASR) evaluation module developed as part of the WANAS Graduation Project.

The main objective is to evaluate and compare Whisper models for English speech transcription.

## Models Evaluated
- OpenAI Whisper Medium (English): `openai/whisper-medium.en`
- OpenAI Whisper Large-v3-Turbo: `openai/whisper-large-v3-turbo`

## Dataset
- Dataset: English American Male Test Set
- Number of test samples: 7,485

The dataset is not included in this repository. Please refer to the original dataset source and follow its access instructions.

## Evaluation Metrics
The models were evaluated using:
- Word Error Rate (WER)
- Character Error Rate (CER)
- Mean Sample WER
- Mean Sample CER

## Results

| Metric | Whisper Medium.en | Whisper Large-v3-Turbo |
|---|---:|---:|
| Corpus WER | 5.60% | **4.80%** |
| Corpus CER | 1.99% | **1.62%** |
| Mean Sample WER | 8.64% | **5.14%** |
| Mean Sample CER | 5.13% | **1.84%** |
| Processed Samples | 7,485 | 7,485 |

## Female Voice Testing
A preliminary test was conducted using 30 female English voice samples to examine the model's transcription performance across female speakers.

This test is considered preliminary and is not part of the main quantitative evaluation.

## Repository Structure
- `notebooks/`: Evaluation notebooks.
- `results/`: Evaluation results and comparison files.
- `reports/`: Evaluation reports.
- `requirements.txt`: Required Python packages.

## Notes
- The evaluation was performed using the same English test set for both models.
- Dataset files and large model weights are not included in this repository.

## Part of WANAS Graduation Project
WANAS is a personalized memory assistance system designed to support elderly people..
