 # Monitoring Model Performance Degradation

In production, I would monitor the SMS spam model to ensure it continues to make reliable predictions as
message patterns change over time.

The main metrics I would track are accuracy, spam recall, false negatives, prediction confidence, and the
distribution of `ham` versus `spam` predictions. Spam recall is especially important because it shows how
many actual spam messages are correctly detected.

I would also monitor data drift by checking whether new messages differ from the training data in areas
such as message length, use of links, phone numbers, promotional keywords, and unusual formatting.

When true labels become available, I would compare them with the model predictions and recalculate
precision, recall, F1-score, and accuracy. If spam recall drops, false negatives increase, or prediction
confidence becomes low, the model should be retrained with newer labeled SMS data.

I would also monitor API health, including response time, request volume, and error rate, to ensure the
deployed REST API remains reliable.