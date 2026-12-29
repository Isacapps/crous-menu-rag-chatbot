# AI'm Hungry: a chatbot for university canteen menus

What can I eat today at the Crous restaurants in Strasbourg?
This chatbot reads the menus published online and answers questions about them, with a warning about possible allergens.

Group project by **Adrien Busché, Isabella Cappiello and Diego Fracassi**.

## How it works

1. **Understand the question:** language models from Hugging Face find the restaurant, the day and the meal.
2. **Get the menu:** the page of the restaurant is scraped with BeautifulSoup.
3. **Add allergens:** each dish is matched with the most similar of 6,930 recipes (sentence embeddings).
4. **Answer (RAG):** the menu is translated, split and stored as vectors; the most relevant parts are passed to an OpenAI model, which writes the answer.

**Tools:** Python, LangChain, OpenAI API, Hugging Face, sentence-transformers, BeautifulSoup, Google Cloud Translation, Streamlit

## Example

From the project notebook, January 2025:

> **What can I find at Esplanade for the diner?**
>
> For dinner at Esplanade on Monday, January 13, 2025, you can enjoy the following menu items on the 1st floor:
>
> **Main Courses:**
> - Beef fricadelle with cream sauce
> - Green beans
> - Roasted potatoes
> - Arrabiata pasta gratin
>
> [...]

## Run it

You need an OpenAI API key and a Google Cloud service account with the Translation API enabled. Both services may charge for use.

```
pip install -r requirements.txt
streamlit run menu.py
```

Before starting, copy `.env.example` to `.env` and add your keys.

## Limitations

- **Allergens are estimates** based on similar recipes and can be wrong or missing. Do not rely on them if you have an allergy.
- The answers were not evaluated with a test set.
- The app depends on the structure of the Crous website, which can change.
- Models are loaded again at each question, so answers are slow.

## Files

- `menu.py`: Streamlit app
- `menu_functions.py`: scraping, allergens, translation and RAG
- `data/recipe_allergens.csv`: recipe names (in French) and allergens, from recipes on Giallozafferano

## Authors

Adrien Busché, Isabella Cappiello and Diego Fracassi, with equal credit. Advanced Programming course, Université de Strasbourg, 2024-2025.

*This version was cleaned in December 2026: API keys and local paths removed, scraping updated to the new Crous website, and errors in the prompt and in the allergen list corrected.*
