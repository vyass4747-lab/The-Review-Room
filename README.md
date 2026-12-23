### Universal Product Intelligence & Review Analytics Platform

**Turning customer reviews into meaningful product intelligence.**

ProductPulse AI is an AI-powered product intelligence platform that discovers products across online sources, collects accessible customer reviews, analyzes customer sentiment, identifies product-specific strengths and weaknesses, and generates actionable insights.

Our goal is to help users understand what customers genuinely think about a product without manually browsing multiple websites and analyzing hundreds of reviews.

---

## 1. Project Vision

Customer reviews contain valuable information about product quality, pricing, performance, packaging, usability, and customer satisfaction. However, this information is scattered across multiple platforms.

ProductPulse AI aims to bring this information together and transform unstructured customer feedback into structured, meaningful, and actionable product intelligence.

### Core Capabilities

- **Product Discovery:** Discover relevant product listings across supported online platforms.
- **Product Verification:** Identify the correct product and distinguish between different variants, formulations, and sizes.
- **Review Collection:** Collect publicly accessible or API-authorized customer reviews.
- **Data Preprocessing:** Clean, normalize, and prepare raw review data for analysis.
- **Sentiment Analysis:** Classify customer opinions as Positive, Negative, or Neutral.
- **Aspect-Based Analysis:** Identify what customers like or dislike about specific product attributes.
- **Insights Generation:** Extract recurring pros, cons, complaints, and customer preferences.
- **AI-Powered Summarization:** Generate concise product summaries grounded in collected review data.
- **Analytics Dashboard:** Present product intelligence through interactive visualizations.

### Example Use Case

A user searches for:

| Input | Value |
|---|---|
| Brand | Minimalist |
| Product | Vitamin C Serum |

The platform discovers relevant listings, verifies the product and its variant, collects accessible reviews, analyzes customer feedback, and generates a consolidated product intelligence report.

The architecture will remain product-independent, allowing the platform to support different brands, products, and categories without product-specific implementation.

---

## 2. Development Strategy

We will follow a **Dynamic Architecture + Incremental MVP** approach.

The system will be designed to support multiple products and review sources from the beginning. Development, however, will start with one product and one accessible review source to validate the complete pipeline.

| Stage | Scope |
|---|---|
| MVP | One product and one accessible review source |
| Phase 2 | Multiple product listings and review sources |
| Phase 3 | Dynamic product and category support |
| Phase 4 | Advanced analytics and product comparisons |
| Phase 5 | Scalable orchestration and intelligent automation |

**Important:** Starting with one product is a validation strategy, not a product-specific architecture. No product or brand should be hardcoded into the core business logic.

---

## 3. System Architecture

The platform will follow a modular, agent-oriented architecture.

Each agent/component will have a clearly defined responsibility, input, output, and technology stack. A central Orchestrator will coordinate the execution workflow.

### High-Level Workflow

```mermaid
flowchart TD
    A["User Input: Brand + Product"] --> B["FastAPI Backend"]
    B --> C["Orchestrator"]
    C --> D["Product Discovery Agent"]
    D --> E["Product Matching Agent"]
    E --> F{"Product Verified?"}
    F -->|No| G["Reject Match / Request Clarification"]
    F -->|Yes| H["Review Collection Agent"]
    H --> I["Data Preprocessing"]
    I --> J["Sentiment Analysis Agent"]
    J --> K["Aspect Analysis Agent"]
    K --> L["Insights Generation Agent"]
    L --> M["PostgreSQL Database"]
    M --> N["React Analytics Dashboard"]
```

---

## 4. Agent Workflow & Responsibilities

### Agent 1: Orchestrator Agent

**Role:** Central coordinator responsible for managing the complete product analysis workflow.

Responsibilities:
- Receive analysis requests from the backend.
- Initiate agents in the correct execution sequence.
- Pass structured outputs between agents.
- Track workflow and individual agent execution status.
- Handle failures, retries, and conditional execution.
- Combine agent outputs into a unified analysis result.

**Proposed Technology Stack:**
- Python
- LangGraph – Workflow orchestration (planned)
- Pydantic – Structured inputs and outputs
- FastAPI – Backend integration

**Input:** Product analysis request.

**Output:** Coordinated workflow execution status and consolidated results.

### Agent 2: Product Discovery Agent

**Role:** Discover relevant product listings across supported online sources.

Responsibilities:
- Search using brand name and product name.
- Discover relevant product URLs and platforms.
- Extract available product metadata.
- Identify potential sources for review collection.
- Return candidate product listings.

**Proposed Technology Stack:**
- Tavily API / SerpApi – Web search and product discovery.
- HTTPX – HTTP requests.
- BeautifulSoup – HTML parsing where permitted.
- Official Platform APIs – Preferred wherever available.
- Pydantic – Structured listing data.

**Input:** Brand name and product name.

**Output:** Candidate product listings, URLs, source platforms, and available metadata.

### Agent 3: Product Matching & Verification Agent

**Role:** Verify that discovered listings represent the exact product requested by the user.

Responsibilities:
- Compare brand names and product titles.
- Identify unrelated or incorrect listings.
- Distinguish between product variants, sizes, and formulations.
- Calculate matching confidence scores.
- Prevent reviews from unrelated products from entering the analysis.

**Proposed Technology Stack:**
- RapidFuzz – Fuzzy string matching.
- Sentence Transformers – Semantic similarity.
- Python – Matching and validation logic.
- Pydantic – Structured verification results.

**Input:** Requested product and discovered listings.

**Output:** Verified listings, variant details, matching confidence, and rejection reasons.

### Agent 4: Review Collection Agent

**Role:** Collect accessible customer reviews from verified product sources.

Responsibilities:
- Identify available authorized review APIs or endpoints.
- Collect review text and available metadata.
- Handle pagination and rate limits.
- Maintain source attribution.
- Identify and remove duplicate reviews.
- Track collection failures and source limitations.

**Proposed Technology Stack:**
- Official Platform APIs – Preferred collection method.
- HTTPX – API communication.
- BeautifulSoup – Permitted static HTML extraction.
- Playwright – Authorized dynamic-page access, where necessary.
- Pandas – Data handling.

**Input:** Verified product listings and source information.

**Output:** Structured review records containing review text, rating, date, source platform, and source reference wherever available.

### Component 5: Data Preprocessing

**Role:** Convert raw review data into clean and consistent records suitable for NLP analysis.

Responsibilities:
- Remove duplicate and invalid records.
- Handle missing values.
- Normalize review text.
- Detect language where required.
- Prepare text for NLP models.
- Preserve original review data for traceability.

**Proposed Technology Stack:**
- Pandas
- NumPy
- NLTK
- spaCy
- Regular Expressions

**Input:** Raw collected reviews.

**Output:** Cleaned and normalized review dataset.

### Agent 6: Sentiment Analysis Agent

**Role:** Understand the overall sentiment expressed in customer reviews.

Responsibilities:
- Classify reviews as Positive, Negative, or Neutral.
- Generate confidence scores where supported.
- Calculate overall sentiment distribution.
- Identify customer satisfaction patterns.

**Proposed Technology Stack:**
- Hugging Face Transformers
- PyTorch
- Scikit-learn
- Pretrained Sentiment Analysis Models

**Input:** Preprocessed review text.

**Output:** Sentiment labels, confidence scores, and aggregated sentiment statistics.

### Agent 7: Aspect-Based Sentiment Analysis Agent

**Role:** Identify what customers specifically like or dislike about a product.

A review can contain different opinions about different product attributes. For example:

> "The serum works really well, but the packaging leaks."

| Aspect | Sentiment |
|---|---|
| Product Effectiveness | Positive |
| Packaging | Negative |

Responsibilities:
- Identify product-related aspects.
- Extract opinions associated with each aspect.
- Classify aspect-level sentiment.
- Aggregate recurring positive and negative feedback.
- Identify frequently discussed product attributes.

**Proposed Technology Stack:**
- Hugging Face Transformers
- spaCy
- Sentence Transformers
- PyTorch
- LLM APIs for structured extraction, where appropriate.

**Input:** Preprocessed reviews and sentiment analysis results.

**Output:** Aspect names, associated opinions, sentiment labels, and aggregated aspect statistics.

### Agent 8: Insights & Summary Agent

**Role:** Transform analyzed review data into understandable and actionable product insights.

Responsibilities:
- Extract common pros and cons.
- Identify recurring customer complaints.
- Summarize overall customer opinions.
- Identify important customer preferences.
- Generate evidence-backed product insights.
- Produce a consolidated product intelligence report.

**Proposed Technology Stack:**
- LLM API
- Pydantic Structured Outputs
- Sentence Transformers, where useful for grouping similar feedback.

**Input:** Sentiment results, aspect analysis, and supporting review records.

**Output:**
- Overall product summary.
- Common advantages and disadvantages.
- Frequently mentioned aspects.
- Key customer concerns.
- Supporting review references.

**Important:** LLM-generated insights must be grounded in actual collected review data. The system must not invent customer experiences or unsupported product claims.

---

## 5. Technology Stack

The following is the proposed technology stack. Final selections will depend on API availability, implementation requirements, model performance, and cost.

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | React.js | User interface |
| Frontend Language | TypeScript | Type safety |
| Styling | Tailwind CSS | UI styling |
| API Client | Axios | Frontend-backend communication |
| Backend | Python + FastAPI | REST API development |
| Validation | Pydantic | Request and response validation |
| ORM | SQLAlchemy | Database operations |
| Migrations | Alembic | Database schema management |
| Database | PostgreSQL | Persistent data storage |
| Search | Tavily / SerpApi | Product and source discovery |
| HTTP Client | HTTPX | API communication |
| HTML Parsing | BeautifulSoup | Permitted HTML extraction |
| Browser Automation | Playwright | Authorized dynamic-page access |
| Data Processing | Pandas, NumPy | Review processing |
| NLP | NLTK, spaCy | Text preprocessing |
| Machine Learning | Scikit-learn, PyTorch | Model development and evaluation |
| Pretrained Models | Hugging Face | NLP and sentiment analysis |
| Semantic Similarity | Sentence Transformers | Product matching and text similarity |
| LLM | LLM API | Structured insights and summaries |
| Orchestration | LangGraph (planned) | Workflow coordination |
| Version Control | Git + GitHub | Source control and collaboration |

### Technology Selection Principles

- Prefer official APIs wherever available.
- Use search APIs for source discovery, not as a guarantee of complete review access.
- Use pretrained models initially instead of training every model from scratch.
- Evaluate NLP models using manually labelled samples and appropriate metrics such as Precision, Recall, and F1-score.
- Introduce orchestration frameworks and additional infrastructure only when the workflow requires them.

---

## 6. Database Architecture

PostgreSQL will be the primary relational database.

Initial proposed tables:

| Table | Responsibility |
|---|---|
| products | Stores requested product information |
| product_listings | Stores discovered product listings |
| reviews | Stores collected customer reviews |
| review_analyses | Stores overall sentiment results |
| aspect_analyses | Stores aspect-level sentiment results |
| product_insights | Stores generated product summaries and insights |
| analysis_jobs | Tracks analysis requests and execution status |

### Initial Entity Relationships

```mermaid
erDiagram
    PRODUCTS ||--o{ PRODUCT_LISTINGS : has
    PRODUCT_LISTINGS ||--o{ REVIEWS : contains
    REVIEWS ||--o| REVIEW_ANALYSES : receives
    REVIEWS ||--o{ ASPECT_ANALYSES : contains
    PRODUCTS ||--o{ PRODUCT_INSIGHTS : generates
    PRODUCTS ||--o{ ANALYSIS_JOBS : tracks
```

The schema will evolve as the project requirements and data sources become clearer.

---

## 7. Backend API Design

Initial proposed REST API endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend health check |
| POST | `/api/v1/products/analyze` | Initiate product analysis |
| GET | `/api/v1/analysis/{job_id}` | Retrieve analysis job status |
| GET | `/api/v1/products/{product_id}` | Retrieve product information |
| GET | `/api/v1/products/{product_id}/reviews` | Retrieve collected reviews |
| GET | `/api/v1/products/{product_id}/sentiment` | Retrieve sentiment statistics |
| GET | `/api/v1/products/{product_id}/insights` | Retrieve generated insights |

Long-running product discovery and review analysis tasks will eventually be handled asynchronously.

---

## 8. End-to-End Data Flow

1. User submits brand name and product name through the frontend.
2. FastAPI receives and validates the request using Pydantic.
3. The backend creates an analysis job.
4. The Orchestrator initiates the Product Discovery Agent.
5. Discovered listings are passed to the Product Matching Agent.
6. Verified listings are passed to the Review Collection Agent.
7. Collected reviews are cleaned by the preprocessing component.
8. Sentiment Analysis Agent classifies customer feedback.
9. Aspect Analysis Agent identifies product-specific opinions.
10. Insights Agent generates summaries, pros, cons, and key findings.
11. Results are stored in PostgreSQL.
12. The React dashboard displays the final product intelligence report.

---

## 9. Frontend Dashboard

The React frontend will provide an interface for submitting products and exploring analysis results.

Planned dashboard sections:

- Product search form.
- Product listing and source information.
- Overall sentiment distribution.
- Aspect-wise sentiment analysis.
- Frequently mentioned positive and negative aspects.
- Customer review explorer.
- AI-generated product summary.
- Product comparison (future phase).

**Proposed visualization library:** Recharts.

---

## 10. Development Roadmap

| Phase | Development Focus | Expected Outcome |
|---|---|---|
| Phase 1 | Backend foundation, schemas, database setup | Working backend foundation |
| Phase 2 | Product discovery and matching | Verified product listings |
| Phase 3 | Review collection and preprocessing | Structured review dataset |
| Phase 4 | Sentiment and aspect analysis | Analyzed customer feedback |
| Phase 5 | Insights generation and backend integration | Complete analysis pipeline |
| Phase 6 | React dashboard and API integration | End-to-end MVP |
| Phase 7 | Testing, optimization, and documentation | Stable MVP |
| Future | Multi-source support, comparisons, and scaling | Expanded product intelligence platform |

Detailed task-level planning will be maintained in [`docs/DEVELOPMENT_ROADMAP.md`](docs/DEVELOPMENT_ROADMAP.md).

---

## 11. Engineering Principles

1. **Modularity:** Every agent and service should have a clearly defined responsibility.
2. **Product Independence:** Core business logic must not be hardcoded for specific brands or products.
3. **Data Accuracy:** Incorrect product matches and unrelated reviews must be filtered out.
4. **Traceability:** Insights should be traceable to their original review sources.
5. **Grounded AI:** Generated summaries must be supported by collected evidence.
6. **Reliability:** Implement validation, error handling, retries, and execution status tracking.
7. **Scalability:** Design the database and processing workflow to support future growth.
8. **Responsible Collection:** Follow source-specific terms, permissions, and rate limits.
9. **Incremental Development:** Implement and test components independently before full integration.
10. **Maintainability:** Keep agents, services, schemas, and database operations separated.

---

## 12. Daily Development & Reporting Workflow

Development will follow an incremental workflow to maintain transparency and track progress.

### Daily Development Cycle

1. Review the current development roadmap.
2. Identify the day's development objective.
3. Select a specific agent, service, or feature.
4. Implement the component with clearly defined inputs and outputs.
5. Test the implementation independently.
6. Integrate it with existing components where applicable.
7. Commit and push verified changes to GitHub.
8. Update project documentation and development status.
9. Share a daily progress report with the mentor.

### Daily Mentor Update Format

**Date:**

**Today's Objective:**
- Planned development task.

**Work Completed:**
- Components implemented.
- Files/modules modified.
- Functionalities completed.

**Technical Decisions:**
- Technologies or approaches selected.
- Reason behind important decisions.

**Testing:**
- Test cases executed.
- Results and observations.

**Challenges / Blockers:**
- Issues encountered.
- Dependencies or clarifications required.

**Next Steps:**
- Planned tasks for the next working day.

---

## 13. Project Setup

### Prerequisites

- Python 3.11+
- Node.js
- PostgreSQL
- Git

### Backend Setup

```bash
# Clone repository
git clone <repository-url>

# Navigate to backend
cd backend

# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start development server
uvicorn app.main:app --reload
```

Backend: `http://127.0.0.1:8000`

Swagger API Documentation: `http://127.0.0.1:8000/docs`

### Environment Configuration

Create a `.env` file using `.env.example` as a reference.

Example:

```env
DATABASE_URL=
TAVILY_API_KEY=
SERPAPI_API_KEY=
LLM_API_KEY=
```

Never commit API keys, passwords, or sensitive credentials to GitHub.

---

## 14. Current Project Status

**Development Stage:** Initial Backend Development

| Component | Status |
|---|---|
| Project architecture | Initial proposal prepared |
| Repository structure | Created |
| FastAPI setup | Running locally |
| Health endpoint | Initial implementation |
| Product request schema | Initial implementation |
| Product analysis endpoint | In progress |
| PostgreSQL integration | Pending |
| Product discovery | Pending |
| Product matching | Pending |
| Review collection | Pending |
| Data preprocessing | Pending |
| Sentiment analysis | Pending |
| Aspect analysis | Pending |
| Insights generation | Pending |
| React frontend | Pending |

*This section will be updated as development progresses.*

---

## 15. Project Objective

ProductPulse AI aims to become a universal product intelligence platform that helps users move beyond star ratings and understand the actual customer experience behind every product.

**Not just collecting reviews. Understanding what customers are really saying.**