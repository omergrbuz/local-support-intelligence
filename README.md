# Local Support Intelligence

A local LLM-powered customer feedback analysis system built with Python, FastAPI, Streamlit, SQLite, and Ollama.

The project analyzes Turkish customer reviews and extracts structured insights, including issue category, sentiment, priority, and a concise summary. It also identifies cases that require human review.

## Key Features

- **Customer feedback classification:** Categorizes reviews into seven predefined categories.
- **Sentiment analysis:** Identifies positive, negative, neutral, and mixed sentiment.
- **Priority assessment:** Assigns low, medium, or high priority.
- **Automatic summarization:** Generates concise summaries of customer feedback.
- **Human review detection:** Flags refund-related and high-priority cases.
- **REST API:** Provides endpoints for review analysis, retrieval, health checks, and analytics.
- **Data persistence:** Stores analysis results in a local SQLite database.
- **Model evaluation:** Compares local LLM performance using a synthetic Turkish holdout dataset.
- **Batch processing:** Includes a workflow for analyzing multiple customer reviews.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Ollama | Local LLM inference |
| Qwen3.5 4B | Primary classification model |
| Gemma3 4B | Benchmark baseline |
| FastAPI | REST API |
| Streamlit | User interface |
| SQLite | Local data storage |
| SQLAlchemy | Database interaction |
| Pydantic | Structured output validation |
| Pytest | Automated testing |

## System Architecture

```text
                   Customer Reviews
                          |
             +------------+------------+
             |                         |
        Streamlit UI               FastAPI
                                       |
                                Analysis Function
                                       |
                                  Ollama
                                       |
                               Local LLM Model
                                       |
                              Structured Output
                                       |
                         +-------------+-------------+
                         |                           |
                    Pydantic                    Business Rules
                    Validation                  Human Review
                         |                           |
                         +-------------+-------------+
                                       |
                                  SQLite DB
                                       |
                            Analytics and Reporting
```

## Classification Structure

### Categories

| Category | Description |
|---|---|
| `shipping` | Delivery, cargo, courier, and shipment issues |
| `payment` | Payment methods, transactions, and billing |
| `refund` | Refund requests, return conditions, and reimbursement |
| `product_quality` | Product quality, defects, durability, and features |
| `technical` | Website, application, account, and technical issues |
| `customer_service` | Customer support and representative service quality |
| `other` | Topics outside the defined categories |

### Sentiment Labels

- `positive`
- `negative`
- `neutral`
- `mixed`

### Priority Levels

- `low`
- `medium`
- `high`

### Human Review Rule

A review is flagged for human review when:

- Its category is `refund`, or
- Its priority is `high`.

This rule is applied by the application after the LLM returns its structured analysis.

## Model Evaluation

Two local language models were evaluated using the same 100-example synthetic Turkish holdout dataset and the same system prompt.

### Benchmark Results

| Metric | Qwen3.5 4B | Gemma3 4B |
|---|---:|---:|
| Category Accuracy | **94.00%** | 91.00% |
| Category Macro F1 | **0.9399** | 0.9105 |
| Sentiment Accuracy | **82.00%** | 72.00% |
| Sentiment Macro F1 | **0.8003** | 0.6583 |
| Mixed Sentiment Recall | **34.62%** | 7.69% |
| Mean Latency | 1.3451 s | **1.2571 s** |
| Median Latency | 1.3365 s | **1.2418 s** |
| P95 Latency | 1.4898 s | **1.4810 s** |
| Throughput | 0.7435 reviews/s | **0.7955 reviews/s** |

### Evaluation Methodology

- Dataset size: 100 synthetic Turkish customer reviews.
- Successful predictions: 100 for each model.
- Failed predictions: 0 for each model.
- Prediction coverage: 100%.
- Both models used the same system prompt.
- Warm-up inference was excluded from the reported performance metrics.
- Dataset and prompt hashes were recorded to support reproducibility.

**Dataset SHA-256:**

`d9ce2634bc9127097dd780c6ac440c77bae7b4e38e36f36318e139e5cdca1c79`

**System Prompt SHA-256:**

`e6c98d63a918168fc53e2f75af8c3091263af408f79542c12a02da584cb75304`

### Model Selection

Qwen3.5 4B was selected as the primary model because it achieved better category and sentiment classification results.

Gemma3 4B showed slightly lower inference latency and higher throughput, but its sentiment classification performance was noticeably weaker, especially for mixed sentiment.

Mixed sentiment recognition remains an important area for further improvement.

## Project Structure

```text
local-support-intelligence/
│
├── data/
│   ├── reviews.csv
│   ├── evaluation.csv
│   ├── evaluation_v2.csv
│   ├── evaluation_holdout.csv
│   ├── analysis_results.csv
│   ├── evaluation_results.csv
│   ├── evaluation_v2_results.csv
│   ├── holdout_qwen3_5_4b_results.csv
│   ├── holdout_qwen3_5_4b_summary.json
│   ├── holdout_gemma3_4b_results.csv
│   └── holdout_gemma3_4b_summary.json
│
├── tests/
│   └── test_ticket_analyzer.py
│
├── api.py
├── batch_analysis.py
├── dashboard.py
├── database.py
├── test_llm.py
├── evaluate_model.py
├── evaluate_model_v2.py
├── evaluate_holdout.py
├── requirements.txt
├── .gitignore
└── README.md
```

The local SQLite database (`analysis.db`) is generated for application use and is not included in the repository.

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Ollama

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/local-support-intelligence.git
cd local-support-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the primary model

```bash
ollama pull qwen3.5:4b
```

For optional Gemma benchmarking:

```bash
ollama pull gemma3:4b
```

Make sure the Ollama service is running before starting the application.

## Running the Application

### Start the FastAPI backend

```bash
uvicorn api:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### Start the Streamlit dashboard

Open another terminal in the project directory:

```bash
streamlit run dashboard.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Database health check |
| POST | `/reviews/analyze` | Analyze a customer review |
| GET | `/reviews` | Retrieve analyzed reviews |
| GET | `/stats` | Review analytics and distributions |

### Example Request

`POST /reviews/analyze`

```json
{
  "review_text": "The product quality is excellent, but the delivery was very late."
}
```

The API returns a structured analysis containing the review ID, category, sentiment, priority, summary, human review flag, and processing status.

## Running Tests

Run the automated tests with:

```bash
python -m pytest tests/ -v
```

The current test suite covers input validation, human review business rules, and invalid LLM output validation.

## Limitations and Future Improvements

- Evaluation results are based on a relatively small synthetic dataset and should not be interpreted as production performance.
- Mixed sentiment classification requires further improvement.
- Evaluation on larger, independently collected real-world datasets would provide stronger evidence of generalization.
- Human review rules can be expanded to account for additional business scenarios.
- Batch inference performance and API reliability can be further optimized.

## Project Goal

This project explores how locally hosted language models can be integrated into a practical customer experience analysis workflow, combining structured LLM outputs, backend development, database persistence, and quantitative model evaluation.