
import numpy as np
import torch
from torch import nn
from src.dataset import prepare_data
from src.model import NCF
from src.train import train_loop, test_loop
from config import MODEL_SAVE_PATH, RANDOM_SEED

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, num_users, num_items = prepare_data()
    model = NCF(num_users, num_items)
    model = model.to(device)

    # train the model
    print(f" Training the model ...")
    best_rmse, train_rmses, val_rmses = train_loop(
        train_loader, val_loader, model)
    print(f"Training complete. Best Val RMSE: {best_rmse: .4f}")

    # load the model
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()

    test_mse = test_loop(test_loader, nn.MSELoss(), model)
    test_rmse = torch.sqrt(torch.tensor(test_mse))

    print(f"Test RMSE: {test_rmse: .4f}")
