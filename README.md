# FACTUALITY CLASSIFICATION MODEL
creating a model

===========================================================
FACTUALITY CLASSIFICATION MODEL — OPTIMIZED FAST LOGISTIC (Balanced)
===========================================================

Goal:
----
Train a text classification model to predict whether an
OpenAI/chatbot answer is:
  • factual
  • contradictory
  • irrelevant

Approach:
---------
We use a competition-optimized, fast pipeline tuned for a
custom weighted confusion-matrix ranking where each class
is equally important (33.3% each). This version uses
Logistic Regression (balanced) for speed and stable probabilities.

