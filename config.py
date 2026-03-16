import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RATINGS_FILE = os.path.join(DATA_DIR, "ratings.dat")

# Random split for training and testing
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

RANDOM_SEED = 42

# Model specifications
EMBEDDING_DIM = 128     # size of each user / item embedding vector
MLP_LAYERS = [64, 32]   # hidden layer sizes after the concatenation
DROPOUT = 0.2     # dropout probability inside the MLP

# Training specifications
BATCH_SIZE = 1024    # number of (user, item, rating) triples per gradient step
NUM_EPOCHS = 19
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5    # L2 regularisation

# to save file
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "ncf_model.pt")
