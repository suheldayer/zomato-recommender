# Problem Statement

## AI-Powered Restaurant Recommendation System (Zomato Use Case)

Build an AI-powered restaurant recommendation service inspired by Zomato. The system suggests restaurants that match a user's preferences by combining structured restaurant data with a Large Language Model (LLM).

---

## Objective

Design and implement an application that:

1. **Takes user preferences**, such as location, budget, cuisine and minimum rating.
2. **Uses a real-world dataset** of restaurants.
3. **Uses an LLM** to generate personalized, human-like recommendations.
4. **Displays clear, useful results** to the user.

---

## System Workflow

```
User Input ──► Data Filtering ──► LLM Prompt ──► Ranking + Explanations ──► Output Display
                    ▲
                    │
             Zomato Dataset
           (Hugging Face, preprocessed)
```

### 1. Data Ingestion

- Load and preprocess the Zomato dataset from Hugging Face:
  [ManikaSaini/zomato-restaurant-recommendation](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation)
- Extract the relevant fields, such as:
  - Restaurant name
  - Location
  - Cuisine
  - Cost
  - Rating
  - Other useful attributes

### 2. User Input

Collect these user preferences:

| Preference             | Examples                              |
|------------------------|---------------------------------------|
| Location               | Delhi, Bangalore                      |
| Budget                 | Low, Medium, High                     |
| Cuisine                | Italian, Chinese                      |
| Minimum rating         | e.g., 4.0                             |
| Additional preferences | Family-friendly, quick service, etc.  |

### 3. Integration Layer

- Filter and prepare the relevant restaurant data based on the user's input.
- Pass the structured results into an LLM prompt.
- Design a prompt that helps the LLM reason about and rank the options.

### 4. Recommendation Engine

Use the LLM to:

- **Rank** the candidate restaurants.
- **Explain** why each recommendation fits the user's preferences.
- **Summarize** the choices (optional).

### 5. Output Display

Present the top recommendations in a user-friendly format. Each recommendation shows:

- Restaurant name
- Cuisine
- Rating
- Estimated cost
- AI-generated explanation

---

## Key Components (Summary)

| Component              | Responsibility                                                      |
|------------------------|---------------------------------------------------------------------|
| Data Loader            | Download, clean and normalize the Zomato dataset                   |
| Preference Collector   | Capture location, budget, cuisine, rating and extra preferences    |
| Filter / Retriever     | Narrow the dataset to candidates that match the hard constraints   |
| Prompt Builder         | Format the candidates and preferences into a structured LLM prompt |
| LLM Recommender        | Rank the candidates, write explanations, optionally summarize      |
| Presentation Layer     | Render the results clearly to the user                             |
