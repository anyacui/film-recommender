import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from config import BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MODEL_SAVE_PATH
from src.model import NCF

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_loop(train_loader: DataLoader, val_loader: DataLoader, model, num_epochs=NUM_EPOCHS, save_path=MODEL_SAVE_PATH):
    # initialise the loss function
    loss_fn = nn.MSELoss()
    # optimisation loop (each iteration of the optimisation is called one epoch)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    best_rmse = float('inf')

    train_rmses = []
    val_rmses = []

    # Train and validate for each epoch
    for epoch in range(num_epochs):
        # Track total loss across each epoch
        total_loss = 0
        # Set model to training mode
        model.train()

        # for each batch in train_loader, train the model with the users, items and actual ratings (each is tensor of shape [1024])
        for user_ids, item_ids, ratings in train_loader:
            user_ids = user_ids.to(device)
            item_ids = item_ids.to(device)
            ratings = ratings.to(device)

            optimizer.zero_grad()
            pred = model(user_ids, item_ids)
            loss = loss_fn(pred, ratings)
            loss.backward()
            optimizer.step()

            # update total loss
            total_loss += loss.item()  # using .item to get scalar because loss is a tensor

        # calculate overall stats for this epoch
        epoch_loss = total_loss / len(train_loader)
        epoch_rmse = torch.sqrt(torch.tensor(epoch_loss))

        epoch_val_loss = test_loop(val_loader, loss_fn, model)
        epoch_val_rmse = torch.sqrt(torch.tensor(epoch_val_loss))

        # if lower rmse that seen before, save
        if epoch_val_rmse < best_rmse:
            best_rmse = epoch_val_rmse
            torch.save(model.state_dict(), save_path)

        # print
        print(
            f"Epoch {epoch+1} / {num_epochs} | Train RMSE: {epoch_rmse} | Val RMSE: {epoch_val_rmse} | Best: {best_rmse}")

        train_rmses.append(epoch_rmse.item())
        val_rmses.append(epoch_val_rmse.item())

    return best_rmse.item(), train_rmses, val_rmses


def test_loop(val_loader: DataLoader, loss_fn, model):
    model.eval()
    with torch.no_grad():
        total_loss = 0
        for user_ids, item_ids, ratings in val_loader:
            user_ids = user_ids.to(device)
            item_ids = item_ids.to(device)
            ratings = ratings.to(device)

            predictions = model(user_ids, item_ids)
            loss = loss_fn(predictions, ratings)
            total_loss += loss.item()
    return total_loss / len(val_loader)

# training loop with custom hyperparameters


def run_experiment(embedding_dim, dropout, num_epochs, num_users, num_items, train_loader, val_loader):
    save_path = f"ncf_emb{embedding_dim}_drop{dropout}_ep{num_epochs}.pt"
    model = NCF(num_users, num_items,
                embedding_dim=embedding_dim,
                dropout=dropout).to(device)

    best_rmse, train_rmses, val_rmses = train_loop(
        train_loader, val_loader, model, num_epochs=num_epochs, save_path=save_path
    )
    return best_rmse, train_rmses, val_rmses
