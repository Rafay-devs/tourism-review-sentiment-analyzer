# Hotel Review Mood Checker

**Tourism Review Sentiment Analyzer (Customer Happiness Dashboard)**

This app reads a hotel review. It tells you if the guest was **happy**, **okay**, or **unhappy**.

- Happy = **Positive**
- Okay = **Neutral**
- Unhappy = **Negative**

**Try the app here:** https://tourism-review-sentiment-analyzer-blyybzqbmte5bqbwjogau6.streamlit.app/

## Who made it

- Abdul Rafay (73765)
- Abdullah Abdul Jabbar (72562)

Class: Artificial Intelligence, BS AI, Fall 2026, Section AI 3 1
Teacher: Anees Tariq
Riphah International University

## The problem

Hotels get many reviews every day.
The owner has no time to read them all.
So the owner can miss a big problem, like a dirty room or rude staff.

## Our idea

We made a computer read the reviews for the owner.
It puts each review into a group: Positive, Neutral, or Negative.
The owner can read the Negative ones first and fix the problems.

## Our data

- We used 20,491 real hotel reviews from TripAdvisor (from Kaggle).
- Each review has stars from 1 to 5.
- 1 or 2 stars = Negative
- 3 stars = Neutral
- 4 or 5 stars = Positive
- Most reviews are Positive (74%). Only a few are Neutral (11%).

## How it works

1. **Clean the words.** We make all letters small. We remove marks like commas. We keep words like "not", because "not clean" is very different from "clean".
2. **Split the data.** 80% is for learning. 20% is locked away for the final test.
3. **Turn words into numbers.** The computer only understands numbers. We use TF-IDF for this.
4. **Try different models.** We tried 3 models and one simple "guess" model.
5. **Pick the best one.** We tested each model 5 times on the learning data.
6. **Final test.** We tested the best model only one time on the locked data.

## Results

| Model | Score (macro F1) |
|---|---|
| **Logistic Regression** | **0.706** (best) |
| Naive Bayes | 0.548 |
| Decision Tree | 0.522 |
| Simple guess (always "Positive") | 0.283 |

**Final test score:** 0.694
**Correct answers:** 82 out of 100
**Speed:** less than 1 millisecond for one review

| Our goal | Did we pass? |
|---|---|
| Better than a simple guess | ✅ Yes |
| Score of 0.75 or more | ❌ No (we got 0.694) |
| Fast (under 1 second) | ✅ Yes |
| Same answer every time | ✅ Yes |

The model is very good at finding happy and unhappy guests.
It is not so good at "okay" (Neutral) reviews, because those reviews have good and bad things mixed together.

## Folders

```
app/       the website (Streamlit)
data/raw/  the hotel reviews
src/       the Python code
models/    the saved model
results/   scores and charts
notebooks/ runs everything from start to end
```

## How to run it on your computer

```bash
pip install -r requirements.txt
python -m src.preprocess
python -m src.eda
python -m src.train_compare
python -m src.final_test
streamlit run app/streamlit_app.py
```

## What it cannot do yet

- It does not understand jokes or sarcasm well.
- It only reads English. It cannot read Urdu.
- It learned from hotels, so it may not be as good for restaurants.

## Being fair and safe

- We do not show the names of the people who wrote the reviews.
- Some reviews online may be fake. Fake reviews can teach the model wrong things.
- The app is to help hotels get better. It must not be used to hide bad reviews.

## Next ideas

- Read Urdu and Roman Urdu reviews.
- Find what the guest is unhappy about: food, staff, room, or price.
- Connect to Google Business so new reviews come in by themselves.