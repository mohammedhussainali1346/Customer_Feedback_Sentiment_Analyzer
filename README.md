# Customer Feedback Sentiment Analyzer

This project analyses Amazon customer reviews and classifies them as Positive, Negative or Neutral.

## Files

- `Customer_Feedback_Sentiment_Analyzer.ipynb` - complete analysis, visualisations and model evaluation.
- `streamlit_app.py` - app for predicting a new review, showing confidence and complaint topic, and downloading the result as Excel.
- `cleaned_amazon_reviews.csv` - dataset used in the notebook.
- `negative_complaint_topics.xlsx` - exported Negative-review topic results.
- `model_comparison.xlsx` - formatted comparison of all three sentiment models.

## How to run

1. Keep the CSV file in the same folder as the notebook.
2. Install packages with `pip install -r requirements.txt`.
3. Run the notebook from top to bottom. This creates the files in the `artifacts` folder and exports `negative_complaint_topics.xlsx`.
4. Run the app with `streamlit run streamlit_app.py`.

## Project features

- Data-quality checks, sentiment distribution and review-length analysis.
- Word clouds for Positive, Negative and Neutral reviews.
- A chart of the most common words in Negative reviews.
- Model A: TF-IDF + Logistic Regression baseline.
- Improved Model A: balanced Logistic Regression using `class_weight="balanced"`.
- Model B: pre-trained Hugging Face RoBERTa model.
- Accuracy, macro precision, macro recall, macro F1-score, weighted F1-score and confusion matrices.
- Saved TF-IDF vectorizer and balanced Logistic Regression model for the app.
- Keyword-based complaint topics: Delivery, Price, Quality, Support and Other.
- Automatic Excel export from the notebook and app.

## Results

Model B (RoBERTa) achieved the highest accuracy at 81.7%. The balanced Logistic Regression model achieved the best macro F1-score at 0.6049, making it the fairer choice across Positive, Negative and Neutral reviews. The app uses the balanced model because it reduces the original model's Positive prediction bias.

## Note

Complaint topics are detected using simple keywords. They are useful for basic reporting but can be improved in the future with a trained topic-classification model.
