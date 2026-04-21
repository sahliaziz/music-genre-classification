# %%
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T
import xgboost as xgb
from datasets import load_datasepred_labels = np.argmax(preds, axis=1)t

# %%
ds = load_dataset("lewtun/music_genres_small")
ds = ds["train"].train_test_split(test_size=0.15)

train = ds["train"]
test = ds["test"]

# %%
get_mfcc = T.MFCC(sample_rate=44100)


def aggregate_features(mfcc_tensor):

    # Calculate stats across the Time dimension (dim=1)
    means = torch.mean(mfcc_tensor, dim=1)
    stds = torch.std(mfcc_tensor, dim=1)
    delta = T.ComputeDeltas()(mfcc_tensor)
    delta2 = T.ComputeDeltas()(delta)
    delta_means = torch.mean(delta, dim=1)
    delta_stds = torch.std(delta, dim=1)
    delta2_means = torch.mean(delta2, dim=1)
    delta2_stds = torch.std(delta2, dim=1)

    # Concatenate them into one long vector
    feature_vector = torch.cat(
        [means, stds, delta_means, delta_stds, delta2_means, delta2_stds], dim=0
    )

    return feature_vector.numpy()


# %% [markdown]
# # Compute features for all training samples

# %%
def _to_mono_tensor(waveform):
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)
    else:
        waveform = waveform.squeeze(0)
    return waveform


def extract_features_from_array(tensor, get_mfcc):
    waveform = _to_mono_tensor(tensor)
    mfcc = get_mfcc(waveform).squeeze(0)
    return aggregate_features(mfcc)


def compute_features_for_dataset(dataset, get_mfcc):
    features_list = []
    labels = np.array([])
    n = len(dataset)
    for i in range(n):
        example = dataset[i]
        audio_field = example.get("audio")
        audio_tensor = audio_field.get_all_samples().data

        feat = extract_features_from_array(audio_tensor, get_mfcc)
        features_list.append(feat)

        label = example.get("genre_id")
        if isinstance(label, (np.integer,)):
            label = int(label)
        labels = np.append(labels, label)

        if (i + 1) % 50 == 0 or i == n - 1:
            print(f"Processed {i + 1}/{n}")

    features_arr = np.vstack(features_list)
    return features_arr, labels

# %%
saved_features = True


if saved_features:
    train_features = np.load("train_features.npy")
    train_labels = np.load("train_labels.npy")
    test_features = np.load("test_features.npy")
    test_labels = np.load("test_labels.npy")
else:
    train_features, train_labels = compute_features_for_dataset(train, get_mfcc)
    test_features, test_labels = compute_features_for_dataset(test, get_mfcc)

    np.save("train_features.npy", train_features)
    np.save("train_labels.npy", train_labels)
    np.save("test_features.npy", test_features)
    np.save("test_labels.npy", test_labels)

# %%
dtrain = xgb.DMatrix(train_features, label=train_labels)
dtest = xgb.DMatrix(test_features, label=test_labels)

params = {
    "objective": "multi:softprob",
    "num_class": 10,
    "eval_metric": ["mlogloss", "merror"],
    "max_depth": 8,
    "eta": 0.05,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "tree_method": "hist",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# %%
num_rounds = 100
model = xgb.train(params, dtrain, num_rounds)

preds = model.predict(dtest)
pred_labels = np.argmax(preds, axis=1)
accuracy = np.mean(pred_labels == test_labels)
print(f"Test Accuracy: {accuracy:.4f}")


