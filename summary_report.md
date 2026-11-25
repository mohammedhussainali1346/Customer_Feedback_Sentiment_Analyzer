# Customer Feedback Sentiment Analyzer Summary

## Objective

The aim of this project is to classify Amazon customer reviews into Positive, Negative and Neutral sentiment categories and present the result in a simple Streamlit dashboard.

## Data and exploration

The project uses the cleaned Amazon reviews dataset. A stratified sample of 5,000 reviews is used so that the sentiment proportions remain the same. The notebook checks missing values, duplicate reviews, review length and sentiment distribution. Word clouds show common language in each sentiment class, while a bar chart highlights the most common words in Negative reviews.

## Models

Model A uses TF-IDF and Logistic Regression. The original model is compared with an improved version using `class_weight="balanced"`. Model B is the pre-trained Hugging Face RoBERTa sentiment model, evaluated on exactly the same test set.

## Results and class imbalance improvement

Positive reviews are much more common than Negative and Neutral reviews. The original Logistic Regression model achieved 81.50% accuracy but a macro F1-score of 0.4620. It identified Positive reviews very well but missed many Negative and Neutral reviews.

The balanced Logistic Regression model achieved 79.60% accuracy and the best macro F1-score, 0.6049. Its Negative recall improved from 0.31 to 0.67, while Neutral recall improved from 0.02 to 0.35. The small decrease in accuracy is acceptable because macro F1 gives equal importance to every sentiment class.

RoBERTa achieved the highest accuracy at 81.70% and weighted F1-score at 0.8250. Its macro F1-score was 0.5997, very close to the balanced model. RoBERTa was used as a pre-trained comparison model and was not fine-tuned on this dataset.

## Bonus features

Negative reviews are assigned a keyword-based complaint topic: Delivery, Price, Quality, Support or Other. The notebook exports these results to `negative_complaint_topics.xlsx`. The Streamlit app also shows a topic for predicted Negative reviews and lets the user download an individual prediction as Excel.

## Recommendation

Use the balanced Logistic Regression model in the Streamlit app because it gives the fairest performance across all three sentiment classes and directly addresses class imbalance. Use RoBERTa as the comparison model because it has slightly higher overall accuracy. Low-confidence predictions should be reviewed manually. Future work can improve topic detection with a trained classifier and collect more Neutral examples.
