# HeLaws

HeLaws is a bilingual (English and Malay) question-answering system for Malaysian legislation. The system retrieves relevant legal sections and uses a language model to write an answer with citations.

KD04403 Natural Language Processing group project, Universiti Malaysia Sabah.

> HeLaws provides legal information, not legal advice. Answers are based on the document versions in the dataset, which may not be the latest law.

## How the system works

1. The user asks a question in English or Malay.
2. BGE-M3 and FAISS find the five most relevant legal sections in the same language.
3. The sections, labelled [A] to [E], are placed in a prompt with the question.
4. Qwen or SEA-LION writes an answer, or refuses if the sections do not contain the answer.
5. The cited letters are checked, and the answer is returned with the Act, section, document version and source link.

## Notebooks

| Stage | File | Purpose |
|---|---|---|
| Data processing and retrieval | `Code/01_Data_Acquisition_EDA.ipynb`, `Code/02_Preprocessing/`, `Code/03_Embedding_Retrieval/` | Prepares the legal sections, builds the search index and evaluates retrieval |
| Model comparison | `Code/04_LLM_RAG.ipynb` | Runs both models on the same 100 test questions and records the answers, citations, speed and memory usage |
| Live question answering | `Code/05_Live_RAG.ipynb` | Connects the search to both models and answers new questions through `ask()` |

Saved outputs are included in the notebooks, so a rerun is not required to view the results.

## Models

| Model | Hugging Face page |
|---|---|
| Qwen3-4B-Instruct-2507 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| Gemma-SEA-LION-v3-9B-IT | https://huggingface.co/aisingapore/Gemma-SEA-LION-v3-9B-IT |
| BGE-M3 (embeddings) | https://huggingface.co/BAAI/bge-m3 |

Both language models are loaded in 4-bit NF4 format. No fine-tuning was carried out.

## Dataset

Source: [endomorphosis/ipfs_malaysia_laws](https://huggingface.co/datasets/endomorphosis/ipfs_malaysia_laws) on Hugging Face.

The final corpus contains 22,846 legal sections from 553 Acts.

Three files are too large for the repository. Download them from the [Releases page](https://github.com/batrisyiabegurdy/helaws-nlp-project/releases) and place them here:

| File | Folder | Needed for |
|---|---|---|
| `pinned_full_law_texts.jsonl.gz` | `Dataset/01_source/` | Data processing |
| `helaws_stage07_results.zip` | `Dataset/02_preprocessing/` | Data processing |
| `helaws_stage08_retrieval_artifacts.zip` | `Dataset/03_retrieval/` | Retrieval and notebook 05 |

Create the `01_source` and `02_preprocessing` folders if they do not exist.

## Installation

1. Download this repository and the three release files, then place everything in a Google Drive folder named `HeLaws`. Keep the same folder structure.
2. Create a Hugging Face access token with **Read** permission.
3. Open a notebook in Google Colab and select **Runtime > Change runtime type > T4 GPU**.
4. Open **Secrets** (the key icon on the left), add the token with the name `HF_TOKEN`, and turn on notebook access.

The first code cell installs the required libraries. A dependency warning about `datasets` may appear and can be ignored.

Never write the token inside a notebook or upload the token to GitHub.

## How to run

### 1. Data processing and retrieval (optional)

These notebooks are only needed to reproduce the corpus and the search index. Run them in this order:

| Notebook, inside `Code/` | Runtime | Input |
|---|---|---|
| `01_Data_Acquisition_EDA.ipynb` | CPU | Dataset from Hugging Face |
| `02_Preprocessing/01_Reconstruct_and_Screen.ipynb` | CPU | Dataset from Hugging Face |
| `02_Preprocessing/02_Source_Integrity_Audit.ipynb` | CPU | `helaws_stage07_results.zip` |
| `03_Embedding_Retrieval/01_Build_Index_and_Development_Check.ipynb` | T4 GPU | `helaws_stage07_results.zip` |
| `03_Embedding_Retrieval/02_Formal_Retrieval_Evaluation.ipynb` | CPU or GPU | `helaws_stage08_retrieval_artifacts.zip` and `Dataset/05_run_inputs/run_inputs.zip` |

Use the ZIP files provided. A newly created ZIP file may fail the file check, even when the contents are the same. The notebooks were reorganised after the original runs and have not been rerun from start to end, so the saved outputs come from the original runs.

`Dataset/04_evaluation/test_questions.csv` and `reference_evidence.csv` contain the reference answers. These files are for evaluation only and must not be given to the language models.

### 2. Model comparison

Notebook: `Code/04_LLM_RAG.ipynb`

1. In Section 4, set `ACTIVE_MODEL` to `'qwen'` or `'sealion'`.
2. Select **Runtime > Run all**.
3. For the other model, select **Runtime > Restart session**, change `ACTIVE_MODEL` and run all cells again.

Results are saved in `Results/05_LLM_Generation/`:

| File | Content |
|---|---|
| `qwen_predictions.csv`, `sealion_predictions.csv` | Answers and citation results for the 100 test questions |
| `qwen_development.csv`, `sealion_development.csv` | Answers for the 12 development questions |
| `computational_metrics.csv` | Speed and memory usage of both models |

### 3. Live question answering

Notebook: `Code/05_Live_RAG.ipynb`

Select **Runtime > Run all**, then ask a question:

```python
result = ask('How many days of paid annual leave does an employee get in a year?',
             language='en', model_name='sealion')
print(result['answer'])
```

| Option | Values |
|---|---|
| `language` | `'en'` (English) or `'ms'` (Malay) |
| `model_name` | `'qwen'` or `'sealion'` |

`ask()` returns the answer, the sources, the citation status, the model name and the time taken in seconds.

## Main settings

| Setting | Value |
|---|---|
| GPU | Tesla T4 (16 GB) |
| Transformers / Accelerate | 5.27.1 / 1.16.0 |
| bitsandbytes / PyTorch | 0.51.0 / 2.14.1 |
| Decoding | Greedy |
| Maximum answer length | 400 tokens |
| Maximum prompt and answer length | 8,192 tokens |

## Team

| Name | Matric No. | Responsibility |
|---|---|---|
| Batrisyia Balqis binti Begurdy | BI23110284 | Answer evaluation and application |
| Jacqueline Nicole James | BI23110387 | Language models and RAG integration |
| Nur Allyssa binti Roslan Sah | BI23110337 | Data preparation and retrieval |
