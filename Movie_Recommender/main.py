# Recommender systems use machine learning to predict what you would like either off of:
# Collaborative - Predicting what you like based on other people
# Content-based - Predicting what you like based on yourself.

import numpy as np
from lightfm.datasets import fetch_movielens
from lightfm import LightFM

# Fetch data and format it

data = fetch_movielens(min_rating = 4.0)

# Print training and testing data
print(repr(data['train']))
print(repr(data['test']))

# Create model 
model = LightFM(loss = 'warp')

# Train model
model.fit(data['train'], epochs=30, num_threads=2)

