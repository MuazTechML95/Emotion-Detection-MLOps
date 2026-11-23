# Data card: data/emotion.csv

- Source: the original Emotion Detection repo, file `emotion.csv`.
- Rows: 40,000 (+ header). Columns: `tweet_id, sentiment, content`.
- SHA-256: cbceef78546853a516edb24689bd9a78cc2a2d6bcc5d5cc9a9e3dee6f923c199
- Classes (13): neutral 8,638; worry 8,459; happiness 5,209; sadness 5,165;
  love 3,842; surprise 2,187; fun 1,776; relief 1,526; hate 1,323;
  empty 827; enthusiasm 759; boredom 179; anger 110.
- Empty texts: 0. Content length median: 69 characters.
- Use: text emotion classification research/demo. This is social media
  text, not a clinical or diagnostic dataset.
